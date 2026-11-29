use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufRead, BufReader, Write},
    sync::Arc,
};

use bullet_compiler::tensor::{DType, DValue, IRTrace, TType, TValue};
use bullet_gpu::{
    buffer::Buffer,
    kernel::{CompiledKernel, KernelSrc},
    pointwise::PointwiseBuilder,
    runtime::{Device, DeviceProps, Gpu, Stream},
};

use crate::optimiser::{OptimiserUpdateResult, OptimiserUpdateSync};

use super::{OptimiserState, utils};

/// Elements per norm bucket. Atomics within one bucket serialise on the same
/// address, so this bounds the contention per slot.
const BUCKET_ELEMS: usize = 256;

#[derive(Clone, Copy, Debug)]
pub struct RangerLiteParams {
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub decay: f32,
    pub clip: Option<(f32, f32)>,
    pub pnm_momentum: f32,
    pub normloss_factor: f32,
    /// Number of elements per norm scope. `0` disables norm loss.
    pub norm_divisor: usize,
    /// Total number of norm scopes. `0` disables norm loss.
    pub norm_scopes: usize,
    /// If true, the scope of an element is `tid % norm_divisor`, otherwise
    /// `tid / norm_divisor`.
    pub norm_by_row: bool,
    /// Elements per norm scope. Required when `norm_scopes > 0`.
    pub norm_elem_per_scope: usize,
}

impl Default for RangerLiteParams {
    fn default() -> Self {
        Self {
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            decay: 0.0,
            clip: None,
            pnm_momentum: 1.0,
            normloss_factor: 1e-4,
            norm_divisor: 1,
            norm_scopes: 0,
            norm_by_row: false,
            norm_elem_per_scope: 0,
        }
    }
}

impl RangerLiteParams {
    pub fn norm_buckets(&self) -> usize {
        if self.norm_scopes == 0 { 0 } else { self.norm_elem_per_scope.div_ceil(BUCKET_ELEMS).max(1) }
    }

    pub fn bucket_slots(&self) -> usize {
        self.norm_scopes * self.norm_buckets()
    }

    fn build_norm_op(&self, size: usize, props: &DeviceProps) -> Result<Option<KernelSrc>, IRTrace> {
        if self.norm_scopes == 0 {
            return Ok(None);
        }

        let builder = PointwiseBuilder::new(size);
        let ty = TType::new(size, DType::F32);
        let bucket_ty = TType::new(self.bucket_slots(), DType::F32);

        let weight_buf = builder.new_buffer(ty);
        let bucket_buf = builder.new_buffer(bucket_ty);

        let tid = builder.tid();
        let weight = weight_buf.read(tid, 0);

        let (scope, pos) = if self.norm_by_row {
            let scope = tid.rem(self.norm_divisor as i32);
            let pos = tid.div(self.norm_divisor as i32);
            (scope, pos)
        } else {
            let scope = tid.div(self.norm_divisor as i32);
            let pos = tid.rem(self.norm_divisor as i32);
            (scope, pos)
        };
        let bucket = pos.div(BUCKET_ELEMS as i32);
        let slot = scope * (self.norm_buckets() as i32) + bucket;
        bucket_buf.atomic_add(slot, weight * weight);
        builder.ir().zero_externally(bucket_buf.node());

        unsafe { Ok(Some(builder.inner().lower("rangerlite_norm".to_string(), props)?)) }
    }

    fn build_scope_sum_op(&self, props: &DeviceProps) -> Result<Option<KernelSrc>, IRTrace> {
        if self.norm_scopes == 0 {
            return Ok(None);
        }

        let nb = self.norm_buckets();
        let builder = PointwiseBuilder::new(self.norm_scopes);
        let bucket_ty = TType::new(self.bucket_slots(), DType::F32);
        let sq_ty = TType::new(self.norm_scopes, DType::F32);

        let bucket_buf = builder.new_buffer(bucket_ty);
        let sq_buf = builder.new_buffer(sq_ty);

        let tid = builder.tid();
        let mut acc = builder.new_constant(0.0, 0);
        for k in 0..nb {
            let idx = tid * (nb as i32) + (k as i32);
            acc = acc + bucket_buf.read(idx, 0);
        }
        sq_buf.write(tid, acc);

        unsafe { Ok(Some(builder.inner().lower("rangerlite_scope_sum".to_string(), props)?)) }
    }

    fn build_zero_op(&self, props: &DeviceProps) -> Result<Option<KernelSrc>, IRTrace> {
        if self.norm_scopes == 0 {
            return Ok(None);
        }

        let (builder, p2size) = PointwiseBuilder::vectorised(self.bucket_slots());
        let bucket_ty = TType::new(self.bucket_slots(), DType::F32);
        let bucket_buf = builder.new_buffer(bucket_ty);

        let tid = builder.tid();
        let zero = builder.new_constant(0.0, p2size);
        bucket_buf.write(tid, zero);

        unsafe { Ok(Some(builder.inner().lower("rangerlite_zero".to_string(), props)?)) }
    }

    pub fn build(&self, size: usize, props: &DeviceProps) -> Result<RangerLiteKernels, IRTrace> {
        let (min, max) = self.clip.unwrap_or((f32::MIN, f32::MAX));
        let norm_op = self.build_norm_op(size, props)?;
        let scope_sum_op = self.build_scope_sum_op(props)?;
        let zero_op = self.build_zero_op(props)?;

        let (builder, p2size) = PointwiseBuilder::vectorised(size);

        let scalar_f = TType::new(1, DType::F32);
        let ty = TType::new(size, DType::F32);

        let gf_buf = builder.new_buffer(scalar_f);
        let lr_buf = builder.new_buffer(scalar_f);
        let parity_buf = builder.new_buffer(scalar_f);
        let inv_bc1_buf = builder.new_buffer(scalar_f);
        let inv_sqrt_bc2_buf = builder.new_buffer(scalar_f);
        let grad_buf = builder.new_buffer(ty);
        let weight_buf = builder.new_buffer(ty);
        let gm_buf = builder.new_buffer(ty);
        let ng_buf = builder.new_buffer(ty);
        let velocity_buf = builder.new_buffer(ty);
        let sq_buf = if self.norm_scopes > 0 {
            Some(builder.new_buffer(TType::new(self.norm_scopes, DType::F32)))
        } else {
            None
        };

        let gf = gf_buf.read(0, 0).splat(p2size);
        let lr = lr_buf.read(0, 0).splat(p2size);
        let parity = parity_buf.read(0, 0).splat(p2size);
        let inv_bc1 = inv_bc1_buf.read(0, 0).splat(p2size);
        let inv_sqrt_bc2 = inv_sqrt_bc2_buf.read(0, 0).splat(p2size);

        let tid = builder.tid();
        let grad = gf * grad_buf.read(tid, p2size);
        let mut weight = weight_buf.read(tid, p2size);
        let gm = gm_buf.read(tid, p2size);
        let ng = ng_buf.read(tid, p2size);
        let velocity = velocity_buf.read(tid, p2size);

        if self.decay > 0.0 {
            weight = weight * (1.0 - self.decay * lr);
        }

        if let Some(sq_buf) = &sq_buf {
            let scope =
                if self.norm_by_row { tid.rem(self.norm_divisor as i32) } else { tid.div(self.norm_divisor as i32) };
            let sq = sq_buf.read(scope, 0).splat(p2size);
            let unorm = sq.sqrt();
            let nf2 = builder.new_constant(2.0 * self.normloss_factor, p2size);
            let corr = nf2 * (1.0 - (unorm + self.eps).recip());
            weight = weight * (1.0 - lr * corr);
        }

        let velocity = self.beta2 * velocity + (1.0 - self.beta2) * grad * grad;
        let denom = (velocity.sqrt() * inv_sqrt_bc2 + self.eps).recip();

        let b1sq = self.beta1 * self.beta1;
        let upd_gm = b1sq * gm + (1.0 - b1sq) * grad;
        let upd_ng = b1sq * ng + (1.0 - b1sq) * grad;
        let active = parity * upd_gm + (1.0 - parity) * upd_ng;
        let other = parity * ng + (1.0 - parity) * gm;

        let f = self.pnm_momentum;
        let noise_norm = ((1.0 + f) * (1.0 + f) + f * f).sqrt();
        let pnm_val = (active * (1.0 + f) - f * other) * (1.0 / noise_norm);

        let step_size = lr * inv_bc1;
        let weight = (weight - step_size * pnm_val * denom).max(min).min(max);

        weight_buf.write(tid, weight);
        gm_buf.write(tid, parity * upd_gm + (1.0 - parity) * gm);
        ng_buf.write(tid, parity * ng + (1.0 - parity) * upd_ng);
        velocity_buf.write(tid, velocity);

        builder.ir().eliminate_common_subexprs()?;

        let update_op = unsafe { builder.inner().lower("rangerlite".to_string(), props)? };
        Ok((update_op, norm_op, scope_sum_op, zero_op))
    }
}

/// The four kernels produced by [`RangerLiteParams::build`]: the main update,
/// the bucketed squared-weight pass, the bucket-to-scope reduction and the
/// bucket zeroing pass.
pub type RangerLiteKernels = (KernelSrc, Option<KernelSrc>, Option<KernelSrc>, Option<KernelSrc>);

pub struct RangerLite<G: Gpu> {
    grad_ma: Arc<Buffer<G>>,
    neg_grad_ma: Arc<Buffer<G>>,
    velocity: Arc<Buffer<G>>,
    bucket_buf: Option<Arc<Buffer<G>>>,
    scope_sq: Option<Arc<Buffer<G>>>,
    update_op: CompiledKernel<G>,
    norm_op: Option<CompiledKernel<G>>,
    scope_sum_op: Option<CompiledKernel<G>>,
    zero_op: Option<CompiledKernel<G>>,
    params: RangerLiteParams,
    step: usize,
    parity_buf: Arc<Buffer<G>>,
    inv_bc1_buf: Arc<Buffer<G>>,
    inv_sqrt_bc2_buf: Arc<Buffer<G>>,
    cpu_parity: TValue,
    cpu_inv_bc1: TValue,
    cpu_inv_sqrt_bc2: TValue,
}

impl<G: Gpu> OptimiserState<G> for RangerLite<G> {
    type Params = RangerLiteParams;

    fn new(device: &Arc<Device<G>>, size: usize, params: Self::Params) -> Result<Self, G::Error> {
        let (update_op, norm_op, scope_sum_op, zero_op) = params.build(size, device.props()).unwrap();

        let buckets = params.bucket_slots();
        let scopes = params.norm_scopes;

        Ok(Self {
            grad_ma: Buffer::from_host(device, &TValue::zeros(DType::F32, size))?,
            neg_grad_ma: Buffer::from_host(device, &TValue::zeros(DType::F32, size))?,
            velocity: Buffer::from_host(device, &TValue::zeros(DType::F32, size))?,
            bucket_buf: if buckets > 0 {
                Some(Buffer::from_host(device, &TValue::zeros(DType::F32, buckets))?)
            } else {
                None
            },
            scope_sq: if scopes > 0 {
                Some(Buffer::from_host(device, &TValue::zeros(DType::F32, scopes))?)
            } else {
                None
            },
            update_op: update_op.compile(device.clone())?,
            norm_op: norm_op.map(|op| op.compile(device.clone())).transpose()?,
            scope_sum_op: scope_sum_op.map(|op| op.compile(device.clone())).transpose()?,
            zero_op: zero_op.map(|op| op.compile(device.clone())).transpose()?,
            params,
            step: 0,
            parity_buf: Buffer::from_host(device, &TValue::zeros(DType::F32, 1))?,
            inv_bc1_buf: Buffer::from_host(device, &TValue::zeros(DType::F32, 1))?,
            inv_sqrt_bc2_buf: Buffer::from_host(device, &TValue::zeros(DType::F32, 1))?,
            cpu_parity: TValue::F32(vec![0.0]),
            cpu_inv_bc1: TValue::F32(vec![0.0]),
            cpu_inv_sqrt_bc2: TValue::F32(vec![0.0]),
        })
    }

    fn update<'a>(
        &'a mut self,
        stream: &Arc<Stream<G>>,
        weights: Arc<Buffer<G>>,
        grads: Arc<Buffer<G>>,
        gradient_factor: Arc<Buffer<G>>,
        learning_rate: Arc<Buffer<G>>,
    ) -> OptimiserUpdateResult<'a, G> {
        assert_eq!(weights.size(), self.grad_ma.size());

        self.step += 1;

        let effective_step = self.step.div_ceil(2) * 2;
        let bc1 = 1.0 - self.params.beta1.powi(effective_step as i32);
        let bc2 = 1.0 - self.params.beta2.powi(self.step as i32);

        self.cpu_parity.write(0, DValue::F32(if self.step % 2 == 1 { 1.0 } else { 0.0 }));
        self.cpu_inv_bc1.write(0, DValue::F32(1.0 / bc1));
        self.cpu_inv_sqrt_bc2.write(0, DValue::F32(1.0 / bc2.sqrt()));

        let mut sync = OptimiserUpdateSync::default();

        sync.push_copy(self.parity_buf.copy_from_host_async(stream, &self.cpu_parity)?);
        sync.push_copy(self.inv_bc1_buf.copy_from_host_async(stream, &self.cpu_inv_bc1)?);
        sync.push_copy(self.inv_sqrt_bc2_buf.copy_from_host_async(stream, &self.cpu_inv_sqrt_bc2)?);

        if let (Some(buckets), Some(scope_sq), Some(norm_op), Some(scope_sum_op), Some(zero_op)) =
            (&self.bucket_buf, &self.scope_sq, &self.norm_op, &self.scope_sum_op, &self.zero_op)
        {
            sync.push_kernel(zero_op.execute(stream.clone(), vec![], vec![buckets.clone()])?);
            sync.push_kernel(norm_op.execute(stream.clone(), vec![weights.clone()], vec![buckets.clone()])?);
            sync.push_kernel(scope_sum_op.execute(stream.clone(), vec![buckets.clone()], vec![scope_sq.clone()])?);
        }

        let mut inputs = vec![
            gradient_factor,
            learning_rate,
            self.parity_buf.clone(),
            self.inv_bc1_buf.clone(),
            self.inv_sqrt_bc2_buf.clone(),
            grads,
        ];
        if let Some(sq) = &self.scope_sq {
            inputs.push(sq.clone());
        }

        sync.push_kernel(self.update_op.execute(
            stream.clone(),
            inputs,
            vec![weights, self.grad_ma.clone(), self.neg_grad_ma.clone(), self.velocity.clone()],
        )?);

        Ok(sync)
    }

    fn reset(&mut self) -> Result<(), G::Error> {
        self.step = 0;
        let size = self.grad_ma.size();
        self.grad_ma.copy_from_host(&TValue::zeros(DType::F32, size))?;
        self.neg_grad_ma.copy_from_host(&TValue::zeros(DType::F32, size))?;
        self.velocity.copy_from_host(&TValue::zeros(DType::F32, size))?;
        if let Some(buckets) = &self.bucket_buf {
            buckets.copy_from_host(&TValue::zeros(DType::F32, buckets.size()))?;
        }
        if let Some(sq) = &self.scope_sq {
            sq.copy_from_host(&TValue::zeros(DType::F32, sq.size()))?;
        }
        Ok(())
    }

    fn write_to_checkpoint(map: &BTreeMap<String, &Self>, path: &str) -> Result<(), G::Error> {
        let grad_ma: Vec<_> = map.iter().map(|(id, single)| (id, &single.grad_ma)).collect();
        let neg_grad_ma: Vec<_> = map.iter().map(|(id, single)| (id, &single.neg_grad_ma)).collect();
        let velocity: Vec<_> = map.iter().map(|(id, single)| (id, &single.velocity)).collect();
        utils::write_weights_to_file::<G>(&grad_ma, &format!("{path}/grad_ma.bin"))?;
        utils::write_weights_to_file::<G>(&neg_grad_ma, &format!("{path}/neg_grad_ma.bin"))?;
        utils::write_weights_to_file::<G>(&velocity, &format!("{path}/velocity.bin"))?;

        let mut file = File::create(format!("{path}/step.txt")).unwrap();
        for (id, single) in map.iter() {
            writeln!(file, "{id},{}", single.step).unwrap();
        }

        Ok(())
    }

    fn load_from_checkpoint(map: &mut BTreeMap<String, &mut Self>, path: &str) -> Result<(), G::Error> {
        let paths = [format!("{path}/grad_ma.bin"), format!("{path}/neg_grad_ma.bin"), format!("{path}/velocity.bin")];
        let mut grad_ma = utils::load_weights_from_file(&paths[0]);
        let mut neg_grad_ma = utils::load_weights_from_file(&paths[1]);
        let mut velocity = utils::load_weights_from_file(&paths[2]);

        let file = File::open(format!("{path}/step.txt")).unwrap();
        let mut steps = BufReader::new(file)
            .lines()
            .map(|s| {
                let s = s.unwrap();
                let mut split = s.split(',');
                (split.next().unwrap().to_string(), split.next().unwrap().parse().unwrap())
            })
            .collect::<Vec<(String, usize)>>();

        grad_ma.sort_by_key(|(id, _)| id.clone());
        neg_grad_ma.sort_by_key(|(id, _)| id.clone());
        velocity.sort_by_key(|(id, _)| id.clone());
        steps.sort_by_key(|(id, _)| id.clone());

        for (((id1, gm), (id2, ng)), ((id3, vel), (id4, step))) in
            grad_ma.into_iter().zip(neg_grad_ma).zip(velocity.into_iter().zip(steps))
        {
            assert_eq!(id1, id2);
            assert_eq!(id1, id3);
            assert_eq!(id1, id4);

            let single = map.get_mut(&id1).unwrap();
            single.grad_ma.copy_from_host(&TValue::F32(gm))?;
            single.neg_grad_ma.copy_from_host(&TValue::F32(ng))?;
            single.velocity.copy_from_host(&TValue::F32(vel))?;
            single.step = step;
        }

        Ok(())
    }

    fn set_params(&mut self, params: Self::Params) -> Result<(), G::Error> {
        self.params = params;

        let size = self.grad_ma.size();
        let device = self.grad_ma.device();
        let (update_op, norm_op, scope_sum_op, zero_op) = params.build(size, device.props()).unwrap();
        self.update_op = update_op.compile(device.clone())?;
        self.norm_op = norm_op.map(|op| op.compile(device.clone())).transpose()?;
        self.scope_sum_op = scope_sum_op.map(|op| op.compile(device.clone())).transpose()?;
        self.zero_op = zero_op.map(|op| op.compile(device.clone())).transpose()?;

        let buckets = self.params.bucket_slots();
        self.bucket_buf = if buckets > 0 {
            Some(Buffer::from_host(&device, &TValue::zeros(DType::F32, buckets))?)
        } else {
            None
        };
        let scopes = self.params.norm_scopes;
        self.scope_sq = if scopes > 0 {
            Some(Buffer::from_host(&device, &TValue::zeros(DType::F32, scopes))?)
        } else {
            None
        };

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bullet_gpu::runtime;

    #[test]
    fn build_kernels() {
        let device = Device::<runtime::mock::MockGpu>::new(0).unwrap();

        let (update, norm, scope_sum, zero) =
            RangerLiteParams::default().build(1024, device.props()).expect("build without norm loss");
        assert!(norm.is_none() && scope_sum.is_none() && zero.is_none());
        let _ = update;

        let params = RangerLiteParams {
            norm_divisor: 1032,
            norm_scopes: 60720,
            norm_elem_per_scope: 1032,
            ..Default::default()
        };
        let (update, norm, scope_sum, zero) = params.build(1024, device.props()).unwrap();
        assert!(norm.is_some() && scope_sum.is_some() && zero.is_some());
        let _ = (update, norm, scope_sum, zero);
    }
}
