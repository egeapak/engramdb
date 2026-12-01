//! Moving data between plain `Vec`s and Burn tensors on the Flex backend.

use anyhow::{anyhow, Result};
use burn::tensor::{Device, Tensor, TensorData};

/// The CPU device. Only the Flex backend is compiled in, so the default
/// device is Flex.
pub fn device() -> Device {
    Device::default()
}

pub fn from_vec<const D: usize>(v: Vec<f32>, shape: [usize; D]) -> Tensor<D> {
    Tensor::from_data(TensorData::new(v, shape), &device())
}

pub fn to_vec<const D: usize>(t: Tensor<D>) -> Result<Vec<f32>> {
    t.into_data()
        .try_into_vec::<f32>()
        .map_err(|e| anyhow!("read tensor: {e:?}"))
}
