//! Shared policies for missing and non-finite numeric values.
//!
//! The policy surface is shared by policy-aware summary, covariance,
//! correlation, entropy, and deviation methods. It deliberately keeps
//! missingness and infinity separate:
//!
//! | Input | Policy | Result |
//! | --- | --- | --- |
//! | finite | any policy | included |
//! | `NaN` | [`MissingDataPolicy::Propagate`] | included; normal IEEE-754 behavior applies |
//! | `NaN` | [`MissingDataPolicy::Omit`] | omitted from the calculation |
//! | `NaN` | [`MissingDataPolicy::Reject`] | returned as a typed error |
//! | `+∞` or `-∞` | [`InfinityPolicy::Propagate`] | included; normal IEEE-754 behavior applies |
//! | `+∞` or `-∞` | [`InfinityPolicy::Reject`] | returned as a typed error |
//!
//! No policy imputes, clips, or silently converts a value. In particular,
//! omission means omission of `NaN` values only; use [`InfinityPolicy::Reject`]
//! when a finite-only calculation is required. Boolean mask workflows and
//! Policy-aware two-input operations omit pairs together, and covariance and
//! correlation use listwise omission across variables. Mask-based workflows
//! remain follow-up API work, while the existing `*_skipnan` methods remain
//! available for compatibility.
//!
//! A finite input is accepted, but finite inputs do not guarantee a finite
//! result: arithmetic can overflow or become indeterminate, and those results
//! follow the operation's floating-point semantics. `Propagate` means that no
//! value filtering occurs; for an order-dependent result, a NaN can therefore
//! produce the existing `UndefinedOrder` error rather than a scalar result.

use crate::errors::{NonFiniteValue, StatisticalError, StatisticalErrorContext};
use num_traits::Float;

/// Controls how `NaN` values are handled when they represent missing data.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MissingDataPolicy {
    /// Keep `NaN` values in the calculation and let the operation's documented
    /// IEEE-754 behavior apply.
    Propagate,
    /// Omit `NaN` values before calculating the result.
    ///
    /// If omission removes every value from an input or summary lane, the
    /// operation returns its ordinary empty-input error.
    Omit,
    /// Return a typed error when a `NaN` value is encountered.
    Reject,
}

/// Controls how positive and negative infinity are handled.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum InfinityPolicy {
    /// Include infinity and let the operation's documented IEEE-754 behavior
    /// apply. This can produce an infinite result or an indeterminate `NaN`
    /// result, such as `∞ - ∞` during variance accumulation.
    Propagate,
    /// Return a typed error when positive or negative infinity is encountered.
    Reject,
}

/// Combined missing-data and infinity policy for numeric operations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NumericPolicy {
    missing_data: MissingDataPolicy,
    infinity: InfinityPolicy,
}

impl NumericPolicy {
    /// Creates a policy with independent controls for missing values and
    /// infinities.
    pub const fn new(missing_data: MissingDataPolicy, infinity: InfinityPolicy) -> Self {
        Self {
            missing_data,
            infinity,
        }
    }

    /// Returns the compatibility policy used by existing methods: NaN and
    /// infinity are propagated according to ordinary floating-point behavior.
    pub const fn propagate() -> Self {
        Self::new(MissingDataPolicy::Propagate, InfinityPolicy::Propagate)
    }

    /// Returns the standard omission policy: NaN is omitted and infinity is
    /// propagated. This is useful when NaN is the missing-value sentinel but
    /// infinity is a meaningful or diagnostically important input.
    pub const fn omit_missing() -> Self {
        Self::new(MissingDataPolicy::Omit, InfinityPolicy::Propagate)
    }

    /// Returns a finite-only policy that rejects both NaN and infinity.
    pub const fn reject_non_finite() -> Self {
        Self::new(MissingDataPolicy::Reject, InfinityPolicy::Reject)
    }

    /// Returns the missing-data behavior.
    pub const fn missing_data(self) -> MissingDataPolicy {
        self.missing_data
    }

    /// Returns the infinity behavior.
    pub const fn infinity(self) -> InfinityPolicy {
        self.infinity
    }
}

impl Default for NumericPolicy {
    fn default() -> Self {
        Self::propagate()
    }
}

/// Applies the shared numeric policy to one value.
pub(crate) fn apply_numeric_policy<A: Float>(
    value: A,
    policy: NumericPolicy,
    context: StatisticalErrorContext,
) -> Result<Option<A>, StatisticalError> {
    if value.is_nan() {
        return match policy.missing_data() {
            MissingDataPolicy::Propagate => Ok(Some(value)),
            MissingDataPolicy::Omit => Ok(None), // * Collection helpers interpret None as “do not include this value”
            MissingDataPolicy::Reject => Err(StatisticalError::NonFiniteValue {
                context,
                value: NonFiniteValue::Nan,
            }),
        };
    }

    if value.is_infinite() && policy.infinity() == InfinityPolicy::Reject {
        return Err(StatisticalError::NonFiniteValue {
            context,
            value: if value > A::zero() {
                NonFiniteValue::PositiveInfinity
            } else {
                NonFiniteValue::NegativeInfinity
            },
        });
    }

    Ok(Some(value))
}

/// Applies the shared policy to a pair of values, omitting the pair when one
/// of its values is omitted as missing.
pub(crate) fn apply_numeric_policy_pair<A: Float>(
    first: A,
    second: A,
    policy: NumericPolicy,
    context: StatisticalErrorContext,
) -> Result<Option<(A, A)>, StatisticalError> {
    let first = apply_numeric_policy(first, policy, context)?;
    let second = apply_numeric_policy(second, policy, context)?;
    match (first, second) {
        (Some(first), Some(second)) => Ok(Some((first, second))),
        _ => Ok(None),
    }
}

/// Collects values after applying the shared policy while retaining the
/// original iterator index in any error context.
pub(crate) fn collect_with_numeric_policy<A, I>(
    values: I,
    policy: NumericPolicy,
    context: StatisticalErrorContext,
) -> Result<Vec<A>, StatisticalError>
where
    A: Float,
    I: IntoIterator<Item = A>,
{
    let values = values.into_iter();
    let (lower_bound, upper_bound) = values.size_hint();
    let mut collected = Vec::with_capacity(upper_bound.unwrap_or(lower_bound));

    for (index, value) in values.enumerate() {
        if let Some(value) = apply_numeric_policy(value, policy, context.with_index(index))? {
            collected.push(value);
        }
    }

    Ok(collected)
}

/// Folds values after applying the shared policy without materializing the
/// retained values. The returned count is the number of values included in the
/// calculation after omission.
pub(crate) fn fold_with_numeric_policy<A, I, R, F>(
    values: I,
    policy: NumericPolicy,
    context: StatisticalErrorContext,
    initial: R,
    mut fold: F,
) -> Result<(R, usize), StatisticalError>
where
    A: Float,
    I: IntoIterator<Item = A>,
    F: FnMut(R, A) -> R,
{
    let mut state = initial;
    let mut count = 0;

    for (index, value) in values.into_iter().enumerate() {
        if let Some(value) = apply_numeric_policy(value, policy, context.with_index(index))? {
            state = fold(state, value);
            count += 1;
        }
    }

    Ok((state, count))
}
