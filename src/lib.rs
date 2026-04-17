// Minimal shim that delegates to `Tensor::index_select`. The upstream crate's
// CUDA fast-path targets candle 0.8.x / cudarc 0.16 APIs and is incompatible
// with candle 0.10.1 / cudarc 0.19. Until the upstream crate is updated, this
// shim satisfies text-embeddings-inference's public API surface while falling
// back to candle's native implementation.
//
// TODO: upstream a candle 0.10.x-compatible fast path (or drop the dep).
pub use candle;
use candle::{Result, Tensor};

pub fn index_select(x: &Tensor, indices: &Tensor, dim: usize) -> Result<Tensor> {
    x.index_select(indices, dim)
}
