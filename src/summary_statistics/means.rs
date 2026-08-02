use super::DescriptiveStatistics;
use super::SummaryStatisticsExt;
use crate::errors::{
    EmptyInput, MultiInputError, ShapeMismatch, StatisticalError, StatisticalErrorContext,
    StatisticalOperation, SummaryStatisticsError,
};
use crate::policies::{
    apply_numeric_policy_pair, collect_with_numeric_policy, fold_with_numeric_policy, NumericPolicy,
};
use ndarray::{Array, ArrayBase, ArrayRef, Axis, Data, Dimension, Ix1, RemoveAxis};
use num_integer::IterBinomial;
use num_traits::{Float, FromPrimitive, Zero};
use std::ops::{Add, AddAssign, Div, Mul};

impl<A, D> SummaryStatisticsExt<A, D> for ArrayRef<A, D>
where
    D: Dimension,
{
    fn descriptive_statistics(&self) -> Result<DescriptiveStatistics<A>, SummaryStatisticsError>
    where
        A: Float + FromPrimitive,
    {
        DescriptiveStatistics::from_iter(self.iter().copied(), NumericPolicy::propagate())
    }

    fn descriptive_statistics_with_policy(
        &self,
        policy: NumericPolicy,
    ) -> Result<DescriptiveStatistics<A>, StatisticalError>
    where
        A: Float + FromPrimitive,
    {
        DescriptiveStatistics::from_iter_with_context(
            self.iter().copied(),
            policy,
            StatisticalErrorContext::new(StatisticalOperation::DescriptiveStatistics),
        )
    }

    fn descriptive_statistics_axis(
        &self,
        axis: Axis,
    ) -> Result<Array<DescriptiveStatistics<A>, D::Smaller>, SummaryStatisticsError>
    where
        A: Float + FromPrimitive,
        D: RemoveAxis,
    {
        if self.is_empty() {
            return Err(SummaryStatisticsError::EmptyInput);
        }

        let shape = self.raw_dim().remove_axis(axis);
        let summaries = self
            .lanes(axis)
            .into_iter()
            .map(|lane| {
                DescriptiveStatistics::from_iter(lane.iter().copied(), NumericPolicy::propagate())
            })
            .collect::<Result<Vec<_>, _>>()?;

        Ok(Array::from_shape_vec(shape, summaries)
            .expect("descriptive-statistics lanes must match the output shape"))
    }

    fn descriptive_statistics_axis_with_policy(
        &self,
        axis: Axis,
        policy: NumericPolicy,
    ) -> Result<Array<DescriptiveStatistics<A>, D::Smaller>, StatisticalError>
    where
        A: Float + FromPrimitive,
        D: RemoveAxis,
    {
        if self.is_empty() {
            return Err(StatisticalError::EmptyInput {
                context: StatisticalErrorContext::axis(
                    StatisticalOperation::DescriptiveStatistics,
                    axis.index(),
                ),
            });
        }

        let shape = self.raw_dim().remove_axis(axis);
        let summaries = self
            .lanes(axis)
            .into_iter()
            .enumerate()
            .map(|(lane_index, lane)| {
                DescriptiveStatistics::from_iter_with_context(
                    lane.iter().copied(),
                    policy,
                    StatisticalErrorContext::axis_lane(
                        StatisticalOperation::DescriptiveStatistics,
                        axis.index(),
                        lane_index,
                    ),
                )
            })
            .collect::<Result<Vec<_>, _>>()?;

        Ok(Array::from_shape_vec(shape, summaries)
            .expect("descriptive-statistics lanes must match the output shape"))
    }

    fn mean_with_policy(&self, policy: NumericPolicy) -> Result<A, StatisticalError>
    where
        A: Float + FromPrimitive,
    {
        let context = StatisticalErrorContext::new(StatisticalOperation::Mean);
        let (sum, count) = fold_with_numeric_policy(
            self.iter().copied(),
            policy,
            context,
            A::zero(),
            |sum, value| sum + value,
        )?;
        if count == 0 {
            Err(StatisticalError::EmptyInput { context })
        } else {
            Ok(sum / A::from_usize(count).expect("length must convert to A"))
        }
    }

    fn weighted_mean_with_policy(
        &self,
        weights: &Self,
        policy: NumericPolicy,
    ) -> Result<A, StatisticalError>
    where
        A: Float + FromPrimitive,
    {
        let context = StatisticalErrorContext::new(StatisticalOperation::WeightedMean);
        let ((weighted_sum, weight_sum), count) = fold_weighted_pairs(
            self,
            weights,
            policy,
            context,
            (A::zero(), A::zero()),
            |(weighted_sum, weight_sum), value, weight| {
                (weighted_sum + value * weight, weight_sum + weight)
            },
        )?;
        if count == 0 {
            Err(StatisticalError::EmptyInput { context })
        } else {
            Ok(weighted_sum / weight_sum)
        }
    }

    fn weighted_sum_with_policy(
        &self,
        weights: &Self,
        policy: NumericPolicy,
    ) -> Result<A, StatisticalError>
    where
        A: Float + FromPrimitive,
    {
        let context = StatisticalErrorContext::new(StatisticalOperation::WeightedSum);
        let (sum, count) = fold_weighted_pairs(
            self,
            weights,
            policy,
            context,
            A::zero(),
            |sum, value, weight| sum + value * weight,
        )?;
        if count == 0 {
            Err(StatisticalError::EmptyInput { context })
        } else {
            Ok(sum)
        }
    }

    fn weighted_mean_axis_with_policy(
        &self,
        axis: Axis,
        weights: &ArrayRef<A, Ix1>,
        policy: NumericPolicy,
    ) -> Result<Array<A, D::Smaller>, StatisticalError>
    where
        A: Float + FromPrimitive,
        D: RemoveAxis,
    {
        let pairs = fold_weighted_axis(
            self,
            axis,
            weights,
            policy,
            StatisticalOperation::WeightedMean,
            (A::zero(), A::zero()),
            |(weighted_sum, weight_sum), value, weight| {
                (weighted_sum + value * weight, weight_sum + weight)
            },
        )?;
        let shape = self.raw_dim().remove_axis(axis);
        let values = pairs
            .into_iter()
            .enumerate()
            .map(|(lane, ((weighted_sum, weight_sum), count))| {
                let context = StatisticalErrorContext::axis_lane(
                    StatisticalOperation::WeightedMean,
                    axis.index(),
                    lane,
                );
                if count == 0 {
                    Err(StatisticalError::EmptyInput { context })
                } else {
                    Ok(weighted_sum / weight_sum)
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Array::from_shape_vec(shape, values)
            .expect("weighted mean lanes must match the output shape"))
    }

    fn weighted_sum_axis_with_policy(
        &self,
        axis: Axis,
        weights: &ArrayRef<A, Ix1>,
        policy: NumericPolicy,
    ) -> Result<Array<A, D::Smaller>, StatisticalError>
    where
        A: Float + FromPrimitive,
        D: RemoveAxis,
    {
        let pairs = fold_weighted_axis(
            self,
            axis,
            weights,
            policy,
            StatisticalOperation::WeightedSum,
            A::zero(),
            |sum, value, weight| sum + value * weight,
        )?;
        let shape = self.raw_dim().remove_axis(axis);
        let values = pairs
            .into_iter()
            .enumerate()
            .map(|(lane, (sum, count))| {
                let context = StatisticalErrorContext::axis_lane(
                    StatisticalOperation::WeightedSum,
                    axis.index(),
                    lane,
                );
                if count == 0 {
                    Err(StatisticalError::EmptyInput { context })
                } else {
                    Ok(sum)
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Array::from_shape_vec(shape, values)
            .expect("weighted sum lanes must match the output shape"))
    }

    fn harmonic_mean_with_policy(&self, policy: NumericPolicy) -> Result<A, StatisticalError>
    where
        A: Float + FromPrimitive,
    {
        let context = StatisticalErrorContext::new(StatisticalOperation::HarmonicMean);
        let (sum, count) = fold_with_numeric_policy(
            self.iter().copied(),
            policy,
            context,
            A::zero(),
            |sum, value| sum + value.recip(),
        )?;
        if count == 0 {
            return Err(StatisticalError::EmptyInput { context });
        }
        Ok(A::from_usize(count).expect("length must convert to A") / sum)
    }

    fn geometric_mean_with_policy(&self, policy: NumericPolicy) -> Result<A, StatisticalError>
    where
        A: Float + FromPrimitive,
    {
        let context = StatisticalErrorContext::new(StatisticalOperation::GeometricMean);
        let (sum, count) = fold_with_numeric_policy(
            self.iter().copied(),
            policy,
            context,
            A::zero(),
            |sum, value| sum + value.ln(),
        )?;
        if count == 0 {
            return Err(StatisticalError::EmptyInput { context });
        }
        Ok((sum / A::from_usize(count).expect("length must convert to A")).exp())
    }

    fn raw_moment_with_policy(
        &self,
        order: u16,
        policy: NumericPolicy,
    ) -> Result<A, StatisticalError>
    where
        A: Float + FromPrimitive,
    {
        Ok(self.raw_moments_with_policy(order, policy)?[usize::from(order)])
    }

    fn raw_moments_with_policy(
        &self,
        order: u16,
        policy: NumericPolicy,
    ) -> Result<Vec<A>, StatisticalError>
    where
        A: Float + FromPrimitive,
    {
        let context = StatisticalErrorContext::new(StatisticalOperation::RawMoment);
        let values = collect_with_numeric_policy(self.iter().copied(), policy, context)?;
        moments_values(&values, order, context)
    }

    fn standardized_moment_with_policy(
        &self,
        order: u16,
        policy: NumericPolicy,
    ) -> Result<A, StatisticalError>
    where
        A: Float + FromPrimitive,
    {
        Ok(self.standardized_moments_with_policy(order, policy)?[usize::from(order)])
    }

    fn standardized_moments_with_policy(
        &self,
        order: u16,
        policy: NumericPolicy,
    ) -> Result<Vec<A>, StatisticalError>
    where
        A: Float + FromPrimitive,
    {
        let central_moments = self.central_moments_with_policy(order, policy)?;
        if order < 2 {
            return Ok(central_moments);
        }
        let standard_deviation = central_moments[2].sqrt();
        Ok(central_moments
            .into_iter()
            .enumerate()
            .map(|(order, moment)| {
                if order < 2 {
                    moment
                } else {
                    moment / standard_deviation.powi(order as i32)
                }
            })
            .collect())
    }

    fn central_moment_with_policy(
        &self,
        order: u16,
        policy: NumericPolicy,
    ) -> Result<A, StatisticalError>
    where
        A: Float + FromPrimitive,
    {
        Ok(self.central_moments_with_policy(order, policy)?[usize::from(order)])
    }

    fn central_moments_with_policy(
        &self,
        order: u16,
        policy: NumericPolicy,
    ) -> Result<Vec<A>, StatisticalError>
    where
        A: Float + FromPrimitive,
    {
        let context = StatisticalErrorContext::new(StatisticalOperation::CentralMoment);
        let values = collect_with_numeric_policy(self.iter().copied(), policy, context)?;
        central_moments_values(&values, order, context)
    }

    fn weighted_var_with_policy(
        &self,
        weights: &Self,
        ddof: A,
        policy: NumericPolicy,
    ) -> Result<A, StatisticalError>
    where
        A: Float + FromPrimitive,
    {
        let context = StatisticalErrorContext::new(StatisticalOperation::WeightedVariance);
        let (state, count) = fold_weighted_pairs(
            self,
            weights,
            policy,
            context,
            (A::zero(), A::zero(), A::zero()),
            update_weighted_variance,
        )?;
        weighted_variance_state(state.0, state.1, state.2, count, ddof, context)
    }

    fn weighted_std_with_policy(
        &self,
        weights: &Self,
        ddof: A,
        policy: NumericPolicy,
    ) -> Result<A, StatisticalError>
    where
        A: Float + FromPrimitive,
    {
        let context = StatisticalErrorContext::new(StatisticalOperation::WeightedStandardDeviation);
        let (state, count) = fold_weighted_pairs(
            self,
            weights,
            policy,
            context,
            (A::zero(), A::zero(), A::zero()),
            update_weighted_variance,
        )?;
        Ok(weighted_variance_state(state.0, state.1, state.2, count, ddof, context)?.sqrt())
    }

    fn weighted_var_axis_with_policy(
        &self,
        axis: Axis,
        weights: &ArrayRef<A, Ix1>,
        ddof: A,
        policy: NumericPolicy,
    ) -> Result<Array<A, D::Smaller>, StatisticalError>
    where
        A: Float + FromPrimitive,
        D: RemoveAxis,
    {
        let pairs = fold_weighted_axis(
            self,
            axis,
            weights,
            policy,
            StatisticalOperation::WeightedVariance,
            (A::zero(), A::zero(), A::zero()),
            update_weighted_variance,
        )?;
        let shape = self.raw_dim().remove_axis(axis);
        let values = pairs
            .into_iter()
            .enumerate()
            .map(|(lane, (state, count))| {
                weighted_variance_state(
                    state.0,
                    state.1,
                    state.2,
                    count,
                    ddof,
                    StatisticalErrorContext::axis_lane(
                        StatisticalOperation::WeightedVariance,
                        axis.index(),
                        lane,
                    ),
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Array::from_shape_vec(shape, values)
            .expect("weighted variance lanes must match the output shape"))
    }

    fn weighted_std_axis_with_policy(
        &self,
        axis: Axis,
        weights: &ArrayRef<A, Ix1>,
        ddof: A,
        policy: NumericPolicy,
    ) -> Result<Array<A, D::Smaller>, StatisticalError>
    where
        A: Float + FromPrimitive,
        D: RemoveAxis,
    {
        let pairs = fold_weighted_axis(
            self,
            axis,
            weights,
            policy,
            StatisticalOperation::WeightedStandardDeviation,
            (A::zero(), A::zero(), A::zero()),
            update_weighted_variance,
        )?;
        let shape = self.raw_dim().remove_axis(axis);
        let values = pairs
            .into_iter()
            .enumerate()
            .map(|(lane, (state, count))| {
                weighted_variance_state(
                    state.0,
                    state.1,
                    state.2,
                    count,
                    ddof,
                    StatisticalErrorContext::axis_lane(
                        StatisticalOperation::WeightedStandardDeviation,
                        axis.index(),
                        lane,
                    ),
                )
                .map(|value| value.sqrt())
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Array::from_shape_vec(shape, values)
            .expect("weighted standard-deviation lanes must match the output shape"))
    }

    fn kurtosis_with_policy(&self, policy: NumericPolicy) -> Result<A, StatisticalError>
    where
        A: Float + FromPrimitive,
    {
        let moments = self.central_moments_with_policy(4, policy)?;
        Ok(moments[4] / moments[2].powi(2))
    }

    fn skewness_with_policy(&self, policy: NumericPolicy) -> Result<A, StatisticalError>
    where
        A: Float + FromPrimitive,
    {
        let moments = self.central_moments_with_policy(3, policy)?;
        Ok(moments[3] / moments[2].sqrt().powi(3))
    }

    fn mean(&self) -> Result<A, EmptyInput>
    where
        A: Clone + FromPrimitive + Add<Output = A> + Div<Output = A> + Zero,
    {
        let n_elements = self.len();
        if n_elements == 0 {
            Err(EmptyInput)
        } else {
            let n_elements = A::from_usize(n_elements)
                .expect("Converting number of elements to `A` must not fail.");
            Ok(self.sum() / n_elements)
        }
    }

    fn weighted_mean(&self, weights: &Self) -> Result<A, MultiInputError>
    where
        A: Copy + Div<Output = A> + Mul<Output = A> + Zero,
    {
        return_err_if_empty!(self);
        let weighted_sum = self.weighted_sum(weights)?;
        Ok(weighted_sum / weights.sum())
    }

    fn weighted_sum(&self, weights: &ArrayRef<A, D>) -> Result<A, MultiInputError>
    where
        A: Copy + Mul<Output = A> + Zero,
    {
        return_err_unless_same_shape!(self, weights);
        Ok(self
            .iter()
            .zip(weights)
            .fold(A::zero(), |acc, (&d, &w)| acc + d * w))
    }

    fn weighted_mean_axis(
        &self,
        axis: Axis,
        weights: &ArrayRef<A, Ix1>,
    ) -> Result<Array<A, D::Smaller>, MultiInputError>
    where
        A: Copy + Div<Output = A> + Mul<Output = A> + Zero,
        D: RemoveAxis,
    {
        return_err_if_empty!(self);
        let mut weighted_sum = self.weighted_sum_axis(axis, weights)?;
        let weights_sum = weights.sum();
        weighted_sum.mapv_inplace(|v| v / weights_sum);
        Ok(weighted_sum)
    }

    fn weighted_sum_axis(
        &self,
        axis: Axis,
        weights: &ArrayRef<A, Ix1>,
    ) -> Result<Array<A, D::Smaller>, MultiInputError>
    where
        A: Copy + Mul<Output = A> + Zero,
        D: RemoveAxis,
    {
        if self.shape()[axis.index()] != weights.len() {
            return Err(MultiInputError::ShapeMismatch(ShapeMismatch {
                first_shape: self.shape().to_vec(),
                second_shape: weights.shape().to_vec(),
            }));
        }

        // We could use `lane.weighted_sum` here, but we're avoiding 2
        // conditions and an unwrap per lane.
        Ok(self.map_axis(axis, |lane| {
            lane.iter()
                .zip(weights)
                .fold(A::zero(), |acc, (&d, &w)| acc + d * w)
        }))
    }

    fn harmonic_mean(&self) -> Result<A, EmptyInput>
    where
        A: Float + FromPrimitive,
    {
        self.map(|x| x.recip())
            .mean()
            .map(|x| x.recip())
            .ok_or(EmptyInput)
    }

    fn geometric_mean(&self) -> Result<A, EmptyInput>
    where
        A: Float + FromPrimitive,
    {
        self.map(|x| x.ln())
            .mean()
            .map(|x| x.exp())
            .ok_or(EmptyInput)
    }

    fn mode(&self) -> Result<A, EmptyInput>
    where
        A: Clone + PartialEq,
    {
        self.modes()?.into_iter().next().ok_or(EmptyInput)
    }

    fn modes(&self) -> Result<Vec<A>, EmptyInput>
    where
        A: Clone + PartialEq,
    {
        if self.is_empty() {
            return Err(EmptyInput);
        }
        Ok(modes(self.iter().cloned()))
    }

    fn mode_axis(&self, axis: Axis) -> Result<Array<A, D::Smaller>, EmptyInput>
    where
        A: Clone + PartialEq,
        D: RemoveAxis,
    {
        if self.is_empty() {
            return Err(EmptyInput);
        }

        Ok(self.map_axis(axis, |lane| {
            modes(lane.iter().cloned())
                .into_iter()
                .next()
                .expect("non-empty lanes must have a mode")
        }))
    }

    fn raw_moment(&self, order: u16) -> Result<A, EmptyInput>
    where
        A: Float + FromPrimitive,
    {
        self.raw_moments(order)
            .map(|moments| moments[usize::from(order)])
    }

    fn raw_moments(&self, order: u16) -> Result<Vec<A>, EmptyInput>
    where
        A: Float + FromPrimitive,
    {
        if self.is_empty() {
            return Err(EmptyInput);
        }
        Ok(moments(self.view(), order))
    }

    fn standardized_moment(&self, order: u16) -> Result<A, EmptyInput>
    where
        A: Float + FromPrimitive,
    {
        self.standardized_moments(order)
            .map(|moments| moments[usize::from(order)])
    }

    fn standardized_moments(&self, order: u16) -> Result<Vec<A>, EmptyInput>
    where
        A: Float + FromPrimitive,
    {
        let central_moments = self.central_moments(order)?;
        if order < 2 {
            return Ok(central_moments);
        }

        let standard_deviation = central_moments[2].sqrt();
        Ok(central_moments
            .into_iter()
            .enumerate()
            .map(|(order, moment)| {
                if order < 2 {
                    moment
                } else {
                    moment / standard_deviation.powi(order as i32)
                }
            })
            .collect())
    }

    fn weighted_var(&self, weights: &Self, ddof: A) -> Result<A, MultiInputError>
    where
        A: AddAssign + Float + FromPrimitive,
    {
        return_err_if_empty!(self);
        return_err_unless_same_shape!(self, weights);
        let zero = A::from_usize(0).expect("Converting 0 to `A` must not fail.");
        let one = A::from_usize(1).expect("Converting 1 to `A` must not fail.");
        assert!(
            !(ddof < zero || ddof > one),
            "`ddof` must not be less than zero or greater than one",
        );
        inner_weighted_var(self, weights, ddof, zero)
    }

    fn weighted_std(&self, weights: &Self, ddof: A) -> Result<A, MultiInputError>
    where
        A: AddAssign + Float + FromPrimitive,
    {
        Ok(self.weighted_var(weights, ddof)?.sqrt())
    }

    fn weighted_var_axis(
        &self,
        axis: Axis,
        weights: &ArrayRef<A, Ix1>,
        ddof: A,
    ) -> Result<Array<A, D::Smaller>, MultiInputError>
    where
        A: AddAssign + Float + FromPrimitive,
        D: RemoveAxis,
    {
        return_err_if_empty!(self);
        if self.shape()[axis.index()] != weights.len() {
            return Err(MultiInputError::ShapeMismatch(ShapeMismatch {
                first_shape: self.shape().to_vec(),
                second_shape: weights.shape().to_vec(),
            }));
        }
        let zero = A::from_usize(0).expect("Converting 0 to `A` must not fail.");
        let one = A::from_usize(1).expect("Converting 1 to `A` must not fail.");
        assert!(
            !(ddof < zero || ddof > one),
            "`ddof` must not be less than zero or greater than one",
        );

        // `weights` must be a view because `lane` is a view in this context.
        let weights = weights.view();
        Ok(self.map_axis(axis, |lane| {
            inner_weighted_var(&lane, &weights, ddof, zero).unwrap()
        }))
    }

    fn weighted_std_axis(
        &self,
        axis: Axis,
        weights: &ArrayRef<A, Ix1>,
        ddof: A,
    ) -> Result<Array<A, D::Smaller>, MultiInputError>
    where
        A: AddAssign + Float + FromPrimitive,
        D: RemoveAxis,
    {
        Ok(self
            .weighted_var_axis(axis, weights, ddof)?
            .mapv_into(|x| x.sqrt()))
    }

    fn kurtosis(&self) -> Result<A, EmptyInput>
    where
        A: Float + FromPrimitive,
    {
        let central_moments = self.central_moments(4)?;
        Ok(central_moments[4] / central_moments[2].powi(2))
    }

    fn skewness(&self) -> Result<A, EmptyInput>
    where
        A: Float + FromPrimitive,
    {
        let central_moments = self.central_moments(3)?;
        Ok(central_moments[3] / central_moments[2].sqrt().powi(3))
    }

    fn central_moment(&self, order: u16) -> Result<A, EmptyInput>
    where
        A: Float + FromPrimitive,
    {
        if self.is_empty() {
            return Err(EmptyInput);
        }
        match order {
            0 => Ok(A::one()),
            1 => Ok(A::zero()),
            n => {
                let mean = self.mean().unwrap();
                let shifted_array = self.mapv(|x| x - mean);
                let shifted_moments = moments(shifted_array, n);
                let correction_term = -shifted_moments[1];

                let coefficients = central_moment_coefficients(&shifted_moments);
                Ok(horner_method(coefficients, correction_term))
            }
        }
    }

    fn central_moments(&self, order: u16) -> Result<Vec<A>, EmptyInput>
    where
        A: Float + FromPrimitive,
    {
        if self.is_empty() {
            return Err(EmptyInput);
        }
        match order {
            0 => Ok(vec![A::one()]),
            1 => Ok(vec![A::one(), A::zero()]),
            n => {
                // We only perform these operations once, and then reuse their
                // result to compute all the required moments
                let mean = self.mean().unwrap();
                let shifted_array = self.mapv(|x| x - mean);
                let shifted_moments = moments(shifted_array, n);
                let correction_term = -shifted_moments[1];

                let mut central_moments = vec![A::one(), A::zero()];
                for k in 2..=n {
                    let coefficients =
                        central_moment_coefficients(&shifted_moments[..=(k as usize)]);
                    let central_moment = horner_method(coefficients, correction_term);
                    central_moments.push(central_moment)
                }
                Ok(central_moments)
            }
        }
    }

    private_impl! {}
}

fn mean_values<A>(values: &[A], context: StatisticalErrorContext) -> Result<A, StatisticalError>
where
    A: Float + FromPrimitive,
{
    if values.is_empty() {
        return Err(StatisticalError::EmptyInput { context });
    }
    let sum = values
        .iter()
        .copied()
        .fold(A::zero(), |sum, value| sum + value);
    Ok(sum / A::from_usize(values.len()).expect("length must convert to A"))
}

fn fold_weighted_pairs<A, D, R, F>(
    values: &ArrayRef<A, D>,
    weights: &ArrayRef<A, D>,
    policy: NumericPolicy,
    context: StatisticalErrorContext,
    initial: R,
    mut fold: F,
) -> Result<(R, usize), StatisticalError>
where
    A: Float,
    D: Dimension,
    F: FnMut(R, A, A) -> R,
{
    if values.shape() != weights.shape() {
        return Err(StatisticalError::ShapeMismatch {
            context,
            first_shape: values.shape().to_vec(),
            second_shape: weights.shape().to_vec(),
        });
    }

    let mut state = initial;
    let mut count = 0;
    for (index, (value, weight)) in values
        .iter()
        .copied()
        .zip(weights.iter().copied())
        .enumerate()
    {
        if let Some((value, weight)) =
            apply_numeric_policy_pair(value, weight, policy, context.with_index(index))?
        {
            state = fold(state, value, weight);
            count += 1;
        }
    }
    Ok((state, count))
}

fn fold_weighted_axis<A, D, R, F>(
    values: &ArrayRef<A, D>,
    axis: Axis,
    weights: &ArrayRef<A, Ix1>,
    policy: NumericPolicy,
    operation: StatisticalOperation,
    initial: R,
    mut fold: F,
) -> Result<Vec<(R, usize)>, StatisticalError>
where
    A: Float,
    D: Dimension,
    R: Clone,
    F: FnMut(R, A, A) -> R,
{
    let context = StatisticalErrorContext::axis(operation, axis.index());
    if values.is_empty() {
        return Err(StatisticalError::EmptyInput { context });
    }
    if values.shape()[axis.index()] != weights.len() {
        return Err(StatisticalError::ShapeMismatch {
            context,
            first_shape: values.shape().to_vec(),
            second_shape: weights.shape().to_vec(),
        });
    }

    values
        .lanes(axis)
        .into_iter()
        .enumerate()
        .map(|(lane, values)| {
            let context = StatisticalErrorContext::axis_lane(operation, axis.index(), lane);
            let mut state = initial.clone();
            let mut count = 0;
            for (index, (value, weight)) in values
                .iter()
                .copied()
                .zip(weights.iter().copied())
                .enumerate()
            {
                if let Some((value, weight)) =
                    apply_numeric_policy_pair(value, weight, policy, context.with_index(index))?
                {
                    state = fold(state, value, weight);
                    count += 1;
                }
            }
            Ok((state, count))
        })
        .collect()
}

fn update_weighted_variance<A>((weight_sum, mean, sum): (A, A, A), value: A, weight: A) -> (A, A, A)
where
    A: Float,
{
    let next_weight_sum = weight_sum + weight;
    let value_minus_mean = value - mean;
    let next_mean = mean + (weight / next_weight_sum) * value_minus_mean;
    let next_sum = sum + weight * value_minus_mean * (value - next_mean);
    (next_weight_sum, next_mean, next_sum)
}

fn weighted_variance_state<A>(
    weight_sum: A,
    _mean: A,
    sum: A,
    count: usize,
    ddof: A,
    context: StatisticalErrorContext,
) -> Result<A, StatisticalError>
where
    A: Float,
{
    if count == 0 {
        return Err(StatisticalError::EmptyInput { context });
    }
    if ddof.is_nan() || ddof < A::zero() || ddof > A::one() {
        return Err(StatisticalError::InvalidDegreesOfFreedom { context });
    }
    Ok(sum / (weight_sum - ddof))
}

fn moments_values<A>(
    values: &[A],
    order: u16,
    context: StatisticalErrorContext,
) -> Result<Vec<A>, StatisticalError>
where
    A: Float + FromPrimitive,
{
    if values.is_empty() {
        return Err(StatisticalError::EmptyInput { context });
    }

    let n = A::from_usize(values.len()).expect("length must convert to A");
    let order = i32::from(order);
    let mut moments = vec![A::one()];
    if order >= 1 {
        moments.push(
            values
                .iter()
                .copied()
                .fold(A::zero(), |sum, value| sum + value)
                / n,
        );
    }
    for power in 2..=order {
        moments.push(
            values
                .iter()
                .copied()
                .fold(A::zero(), |sum, value| sum + value.powi(power))
                / n,
        );
    }
    Ok(moments)
}

fn central_moments_values<A>(
    values: &[A],
    order: u16,
    context: StatisticalErrorContext,
) -> Result<Vec<A>, StatisticalError>
where
    A: Float + FromPrimitive,
{
    if values.is_empty() {
        return Err(StatisticalError::EmptyInput { context });
    }
    match order {
        0 => Ok(vec![A::one()]),
        1 => Ok(vec![A::one(), A::zero()]),
        n => {
            let mean = mean_values(values, context)?;
            let shifted: Vec<A> = values.iter().copied().map(|value| value - mean).collect();
            let shifted_moments = moments_values(&shifted, n, context)?;
            let correction_term = -shifted_moments[1];
            let mut central_moments = vec![A::one(), A::zero()];
            for k in 2..=n {
                let coefficients = central_moment_coefficients(&shifted_moments[..=(k as usize)]);
                central_moments.push(horner_method(coefficients, correction_term));
            }
            Ok(central_moments)
        }
    }
}

/// Private function for `weighted_var` without conditions and asserts.
fn inner_weighted_var<A, D>(
    arr: &ArrayRef<A, D>,
    weights: &ArrayRef<A, D>,
    ddof: A,
    zero: A,
) -> Result<A, MultiInputError>
where
    A: AddAssign + Float + FromPrimitive,
    D: Dimension,
{
    let mut weight_sum = zero;
    let mut mean = zero;
    let mut s = zero;
    for (&x, &w) in arr.iter().zip(weights.iter()) {
        weight_sum += w;
        let x_minus_mean = x - mean;
        mean += (w / weight_sum) * x_minus_mean;
        s += w * x_minus_mean * (x - mean);
    }
    Ok(s / (weight_sum - ddof))
}

/// Returns all values with the greatest frequency, preserving first
/// occurrence order. This deliberately uses `PartialEq` instead of `Hash` so
/// that ordinary floating-point arrays can use the mode API.
fn modes<A, I>(values: I) -> Vec<A>
where
    A: Clone + PartialEq,
    I: IntoIterator<Item = A>,
{
    let mut counts: Vec<(A, usize)> = Vec::new();
    for value in values {
        if let Some(index) = counts.iter().position(|(candidate, _)| candidate == &value) {
            counts[index].1 += 1;
        } else {
            counts.push((value, 1));
        }
    }

    let greatest_frequency = counts
        .iter()
        .map(|(_, frequency)| *frequency)
        .max()
        .unwrap_or(0);
    counts
        .into_iter()
        .filter(|(_, frequency)| *frequency == greatest_frequency)
        .map(|(value, _)| value)
        .collect()
}

/// Returns a vector containing all moments of the array elements up to
/// *order*, where the *p*-th moment is defined as:
///
/// ```text
/// 1  n
/// ―  ∑ xᵢᵖ
/// n i=1
/// ```
///
/// The returned moments are ordered by power magnitude: 0th moment, 1st moment, etc.
///
/// **Panics** if `A::from_usize()` fails to convert the number of elements in the array.
fn moments<A, S, D>(a: ArrayBase<S, D>, order: u16) -> Vec<A>
where
    A: Float + FromPrimitive,
    S: Data<Elem = A>,
    D: Dimension,
{
    let n_elements =
        A::from_usize(a.len()).expect("Converting number of elements to `A` must not fail");
    let order = i32::from(order);

    // When k=0, we are raising each element to the 0th power
    // No need to waste CPU cycles going through the array
    let mut moments = vec![A::one()];

    if order >= 1 {
        // When k=1, we don't need to raise elements to the 1th power (identity)
        moments.push(a.sum() / n_elements)
    }

    for k in 2..=order {
        moments.push(a.map(|x| x.powi(k)).sum() / n_elements)
    }
    moments
}

/// Returns the coefficients in the polynomial expression to compute the *p*th
/// central moment as a function of the sample mean.
///
/// It takes as input all moments up to order *p*, ordered by power magnitude - *p* is
/// inferred to be the length of the *moments* array.
fn central_moment_coefficients<A>(moments: &[A]) -> Vec<A>
where
    A: Float + FromPrimitive,
{
    let order = moments.len();
    IterBinomial::new(order)
        .zip(moments.iter().rev())
        .map(|(binom, &moment)| A::from_usize(binom).unwrap() * moment)
        .collect()
}

/// Uses [Horner's method] to evaluate a polynomial with a single indeterminate.
///
/// Coefficients are expected to be sorted by ascending order
/// with respect to the indeterminate's exponent.
///
/// If the array is empty, `A::zero()` is returned.
///
/// Horner's method can evaluate a polynomial of order *n* with a single indeterminate
/// using only *n-1* multiplications and *n-1* sums - in terms of number of operations,
/// this is an optimal algorithm for polynomial evaluation.
///
/// [Horner's method]: https://en.wikipedia.org/wiki/Horner%27s_method
fn horner_method<A>(coefficients: Vec<A>, indeterminate: A) -> A
where
    A: Float,
{
    let mut result = A::zero();
    for coefficient in coefficients.into_iter().rev() {
        result = coefficient + indeterminate * result
    }
    result
}
