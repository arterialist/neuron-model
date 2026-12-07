"""Rust acceleration package for spiking PAULA."""

from frontier_lab.paula_spiking_rs.bridge import (
    rust_available,
    rust_forward_sequence,
    rust_sparse_drive,
)

__all__ = ["rust_available", "rust_forward_sequence", "rust_sparse_drive"]
