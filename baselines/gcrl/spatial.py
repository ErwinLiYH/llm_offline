"""Flax spatial encoders for GCRL; relabeled goal contents remain unchanged."""
from __future__ import annotations

from typing import Any

import flax.linen as nn
import jax.numpy as jnp

from baselines.data.spatial import position_encoding
from baselines.gcrl.networks import MLP, _activation, ensemblize


def map_channels(values, layout):
    rows, cols = layout["shape"]
    channels = []
    valid = None
    for item in layout["maps"]:
        grid = values[..., item["start"]:item["end"]].reshape(-1, rows, cols)
        current_valid = grid >= 0
        valid = current_valid if valid is None else valid & current_valid
        channels.append(grid == 1)
        if item["name"] == "dynamic_map":
            channels.extend([(grid == 2) | (grid == 4), (grid == 3) | (grid == 4)])
    channels.append(valid)
    return jnp.stack(channels, axis=-1).astype(values.dtype), valid


class _SpatialTrunk(nn.Module):
    shape: tuple[int, int]
    architecture: str
    settings: Any
    activation: str = "relu"
    layer_norm: bool = False

    @nn.compact
    def __call__(self, grid, valid, vector):
        settings = self.settings
        activation = _activation(self.activation)
        batch_size = grid.shape[0]
        if self.architecture == "cnn_map":
            features = grid
            for channels in settings["cnn_channels"]:
                features = activation(nn.Conv(channels, (3, 3), padding="SAME")(features))
                features = features * valid[..., None]
            features = features.reshape(batch_size, -1)
        else:
            dimension = settings["transformer_dim"]
            rows, cols = self.shape
            tokens = nn.Dense(dimension)(grid.reshape(batch_size, rows * cols, -1))
            tokens = tokens + jnp.asarray(position_encoding(rows, cols, dimension))
            cls = self.param("cls_token", nn.initializers.zeros, (1, 1, dimension))
            tokens = jnp.concatenate([jnp.broadcast_to(cls, (batch_size, 1, dimension)), tokens], axis=1)
            valid_tokens = jnp.concatenate(
                [jnp.ones((batch_size, 1), dtype=bool), valid.reshape(batch_size, -1)],
                axis=1,
            )
            # Mask keys, retaining CLS even for an entirely padded observation.
            mask = valid_tokens[:, None, None, :]
            for _ in range(settings["transformer_layers"]):
                hidden = nn.LayerNorm()(tokens)
                tokens = tokens + nn.MultiHeadDotProductAttention(
                    num_heads=settings["transformer_heads"],
                    qkv_features=dimension,
                    dropout_rate=0.0,
                )(hidden, mask=mask)
                hidden = nn.LayerNorm()(tokens)
                hidden = nn.gelu(nn.Dense(settings["transformer_ffn_dim"])(hidden))
                tokens = tokens + nn.Dense(dimension)(hidden)
            features = tokens[:, 0]
        map_features = activation(nn.Dense(settings["map_dim"])(features))
        vector_features = MLP(
            tuple(settings["vector_hidden_units"]),
            activation=self.activation,
            activate_final=True,
            layer_norm=self.layer_norm,
        )(vector)
        return MLP(
            tuple(settings["fusion_hidden_units"]),
            activation=self.activation,
            activate_final=True,
            layer_norm=self.layer_norm,
        )(jnp.concatenate([map_features, vector_features], axis=-1))


class SpatialEncoder(nn.Module):
    """Encode a single full GCRL observation (map grid + numeric vector)."""

    layout: Any
    architecture: str
    settings: Any
    activation: str = "relu"
    layer_norm: bool = False

    @nn.compact
    def __call__(self, values):
        if values.shape[-1] != self.layout["dimension"]:
            raise ValueError("Observation dimension does not match spatial layout")
        grid, valid = map_channels(values, self.layout)
        vector = jnp.take(values, jnp.asarray(self.layout["vector_indices"]), axis=-1)
        return _SpatialTrunk(
            tuple(self.layout["shape"]),
            self.architecture,
            self.settings,
            self.activation,
            self.layer_norm,
        )(grid, valid, vector)


class SpatialConcatEncoder(nn.Module):
    """Jointly encode (state, goal) by channel-concatenating their 2D map grids.

    Matches OGBench's visual ``GCEncoder(concat_encoder=encoder)`` pattern:
    accepts either ``(observations, goals, goal_encoded=False)`` (used by
    ``GoalConditionedActor``) or a single concatenated ``[observations; goals]``
    tensor when ``goals is None`` (used by HIQL ``goal_rep``).
    """

    layout: Any
    architecture: str
    settings: Any
    activation: str = "relu"
    layer_norm: bool = False

    @nn.compact
    def __call__(self, observations, goals=None, goal_encoded: bool = False):
        if goal_encoded:
            raise ValueError("SpatialConcatEncoder expects raw goal observations")
        dim = self.layout["dimension"]
        if goals is None:
            if observations.shape[-1] != 2 * dim:
                raise ValueError("Concatenated (state, goal) dimension does not match spatial layout")
            obs, goal = observations[..., :dim], observations[..., dim:]
        else:
            if observations.shape[-1] != dim or goals.shape[-1] != dim:
                raise ValueError("Observation or goal dimension does not match spatial layout")
            obs, goal = observations, goals
        grid_s, valid_s = map_channels(obs, self.layout)
        grid_g, valid_g = map_channels(goal, self.layout)
        grid = jnp.concatenate([grid_s, grid_g], axis=-1)
        valid = valid_s | valid_g
        vector_indices = jnp.asarray(self.layout["vector_indices"])
        vector = jnp.concatenate(
            [jnp.take(obs, vector_indices, axis=-1), jnp.take(goal, vector_indices, axis=-1)],
            axis=-1,
        )
        return _SpatialTrunk(
            tuple(self.layout["shape"]),
            self.architecture,
            self.settings,
            self.activation,
            self.layer_norm,
        )(grid, valid, vector)


class SpatialEmbedding(nn.Module):
    layout: Any
    architecture: str
    settings: Any
    hidden_dims: Any
    latent_dim: int
    activation: str
    layer_norm: bool

    @nn.compact
    def __call__(self, observations, actions=None):
        features = SpatialEncoder(
            self.layout,
            self.architecture,
            self.settings,
            self.activation,
            self.layer_norm,
        )(observations)
        if actions is not None:
            features = jnp.concatenate([features, actions], axis=-1)
        return MLP(
            (*self.hidden_dims, self.latent_dim),
            activation=self.activation,
            layer_norm=self.layer_norm,
        )(features)


class SpatialBilinearValue(nn.Module):
    layout: Any
    architecture: str
    settings: Any
    hidden_dims: Any
    latent_dim: int
    activation: str
    layer_norm: bool

    def setup(self):
        # Each twin critic owns independent state/action and goal map encoders.
        embedding = ensemblize(SpatialEmbedding, 2)
        kwargs = dict(
            layout=self.layout,
            architecture=self.architecture,
            settings=self.settings,
            hidden_dims=self.hidden_dims,
            latent_dim=self.latent_dim,
            activation=self.activation,
            layer_norm=self.layer_norm,
        )
        self.phi = embedding(**kwargs)
        self.psi = embedding(**kwargs)

    def __call__(self, observations, goals, actions=None, *, info=False):
        phi, psi = self.phi(observations, actions), self.psi(goals)
        values = (phi * psi / jnp.sqrt(self.latent_dim)).sum(axis=-1)
        return (values, phi, psi) if info else values
