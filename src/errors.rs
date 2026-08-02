//! Custom errors returned from our methods and functions.
use noisy_float::types::N64;
use std::error::Error;
use std::fmt;

/// An error that indicates that the input array was empty.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EmptyInput;

impl fmt::Display for EmptyInput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Empty input.")
    }
}

impl Error for EmptyInput {}

/// Identifies a non-finite floating-point value rejected by a numeric policy.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NonFiniteValue {
    /// Not-a-number, used as the missing-value sentinel for floating-point
    /// arrays.
    Nan,
    /// Positive infinity.
    PositiveInfinity,
    /// Negative infinity.
    NegativeInfinity,
}

/// Identifies the statistical operation that produced an error.
///
/// The legacy extension methods continue to return their historical error
/// types. Policy-aware methods use [`StatisticalError`] so callers can retain
/// the operation and location that caused a failure.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StatisticalOperation {
    /// The operation is not known, usually because a legacy error was lifted
    /// into the shared error model.
    Unknown,
    DescriptiveStatistics,
    Mean,
    WeightedMean,
    WeightedSum,
    WeightedVariance,
    WeightedStandardDeviation,
    HarmonicMean,
    GeometricMean,
    RawMoment,
    CentralMoment,
    StandardizedMoment,
    Covariance,
    PearsonCorrelation,
    SpearmanCorrelation,
    KendallTau,
    Entropy,
    KLDivergence,
    CrossEntropy,
    Deviation,
}

impl fmt::Display for StatisticalOperation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            StatisticalOperation::Unknown => "statistical operation",
            StatisticalOperation::DescriptiveStatistics => "descriptive statistics",
            StatisticalOperation::Mean => "mean",
            StatisticalOperation::WeightedMean => "weighted mean",
            StatisticalOperation::WeightedSum => "weighted sum",
            StatisticalOperation::WeightedVariance => "weighted variance",
            StatisticalOperation::WeightedStandardDeviation => "weighted standard deviation",
            StatisticalOperation::HarmonicMean => "harmonic mean",
            StatisticalOperation::GeometricMean => "geometric mean",
            StatisticalOperation::RawMoment => "raw moment",
            StatisticalOperation::CentralMoment => "central moment",
            StatisticalOperation::StandardizedMoment => "standardized moment",
            StatisticalOperation::Covariance => "covariance",
            StatisticalOperation::PearsonCorrelation => "Pearson correlation",
            StatisticalOperation::SpearmanCorrelation => "Spearman correlation",
            StatisticalOperation::KendallTau => "Kendall tau",
            StatisticalOperation::Entropy => "entropy",
            StatisticalOperation::KLDivergence => "KL divergence",
            StatisticalOperation::CrossEntropy => "cross entropy",
            StatisticalOperation::Deviation => "deviation",
        };
        write!(f, "{name}")
    }
}

/// Location metadata attached to a [`StatisticalError`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StatisticalErrorContext {
    /// The operation being evaluated.
    pub operation: StatisticalOperation,
    /// The ndarray axis, when the operation is axis-aware.
    pub axis: Option<usize>,
    /// The zero-based output lane, when the operation is axis-aware.
    pub lane: Option<usize>,
    /// The original zero-based input index within the operation or lane.
    pub index: Option<usize>,
}

impl StatisticalErrorContext {
    /// Creates context for a whole-array operation.
    pub const fn new(operation: StatisticalOperation) -> Self {
        Self {
            operation,
            axis: None,
            lane: None,
            index: None,
        }
    }

    /// Creates context for an axis/lane operation.
    pub const fn axis_lane(operation: StatisticalOperation, axis: usize, lane: usize) -> Self {
        Self {
            operation,
            axis: Some(axis),
            lane: Some(lane),
            index: None,
        }
    }

    /// Creates context for an axis-aware operation before a lane exists.
    pub const fn axis(operation: StatisticalOperation, axis: usize) -> Self {
        Self {
            operation,
            axis: Some(axis),
            lane: None,
            index: None,
        }
    }

    /// Returns this context with an original input index attached.
    pub const fn with_index(self, index: usize) -> Self {
        Self {
            index: Some(index),
            ..self
        }
    }
}

impl fmt::Display for StatisticalErrorContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.operation)?;
        if let Some(axis) = self.axis {
            write!(f, ", axis {axis}")?;
        }
        if let Some(lane) = self.lane {
            write!(f, ", lane {lane}")?;
        }
        if let Some(index) = self.index {
            write!(f, ", index {index}")?;
        }
        Ok(())
    }
}

/// Shared error model for policy-aware statistical operations.
#[derive(Clone, Debug, PartialEq)]
pub enum StatisticalError {
    /// No usable observations remained after applying the numeric policy.
    EmptyInput {
        /// Operation and location metadata.
        context: StatisticalErrorContext,
    },
    /// A numeric policy rejected a NaN or infinity.
    NonFiniteValue {
        /// Operation and location metadata.
        context: StatisticalErrorContext,
        /// The rejected value kind.
        value: NonFiniteValue,
    },
    /// Two inputs had incompatible shapes.
    ShapeMismatch {
        /// Operation metadata.
        context: StatisticalErrorContext,
        /// Shape of the first input.
        first_shape: Vec<usize>,
        /// Shape of the second input.
        second_shape: Vec<usize>,
    },
    /// A required ordering comparison was undefined.
    UndefinedOrder {
        /// Operation and location metadata.
        context: StatisticalErrorContext,
    },
    /// A degrees-of-freedom value cannot be used for the available data.
    InvalidDegreesOfFreedom {
        /// Operation and location metadata.
        context: StatisticalErrorContext,
    },
    /// The input is outside the operation's mathematical domain.
    InvalidDomain {
        /// Operation and location metadata.
        context: StatisticalErrorContext,
    },
}

impl StatisticalError {
    /// Returns the operation and location attached to this error.
    pub fn context(&self) -> StatisticalErrorContext {
        match self {
            StatisticalError::EmptyInput { context }
            | StatisticalError::NonFiniteValue { context, .. }
            | StatisticalError::ShapeMismatch { context, .. }
            | StatisticalError::UndefinedOrder { context }
            | StatisticalError::InvalidDegreesOfFreedom { context }
            | StatisticalError::InvalidDomain { context } => *context,
        }
    }

    /// Returns the operation that produced this error.
    pub fn operation(&self) -> StatisticalOperation {
        self.context().operation
    }
}

impl fmt::Display for StatisticalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let context = self.context();
        match self {
            StatisticalError::EmptyInput { .. } => write!(f, "{context}: empty input"),
            StatisticalError::NonFiniteValue { value, .. } => write!(
                f,
                "{context}: {value} is not permitted by the numeric policy"
            ),
            StatisticalError::ShapeMismatch {
                first_shape,
                second_shape,
                ..
            } => write!(
                f,
                "{context}: array shapes do not match: {first_shape:?} and {second_shape:?}"
            ),
            StatisticalError::UndefinedOrder { .. } => write!(
                f,
                "{context}: undefined ordering between a tested pair of values"
            ),
            StatisticalError::InvalidDegreesOfFreedom { .. } => {
                write!(f, "{context}: invalid degrees of freedom")
            }
            StatisticalError::InvalidDomain { .. } => {
                write!(f, "{context}: input is outside the operation's domain")
            }
        }
    }
}

impl Error for StatisticalError {}

impl From<EmptyInput> for StatisticalError {
    fn from(_: EmptyInput) -> Self {
        StatisticalError::EmptyInput {
            context: StatisticalErrorContext::new(StatisticalOperation::Unknown),
        }
    }
}

impl From<ShapeMismatch> for StatisticalError {
    fn from(error: ShapeMismatch) -> Self {
        StatisticalError::ShapeMismatch {
            context: StatisticalErrorContext::new(StatisticalOperation::Unknown),
            first_shape: error.first_shape,
            second_shape: error.second_shape,
        }
    }
}

impl From<MultiInputError> for StatisticalError {
    fn from(error: MultiInputError) -> Self {
        match error {
            MultiInputError::EmptyInput => EmptyInput.into(),
            MultiInputError::ShapeMismatch(error) => error.into(),
        }
    }
}

impl fmt::Display for NonFiniteValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NonFiniteValue::Nan => write!(f, "NaN"),
            NonFiniteValue::PositiveInfinity => write!(f, "+infinity"),
            NonFiniteValue::NegativeInfinity => write!(f, "-infinity"),
        }
    }
}

/// An error returned when computing a descriptive-statistics summary.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SummaryStatisticsError {
    /// The input array, or one of its summary lanes, was empty.
    EmptyInput,
    /// A pairwise ordering required for the minimum or maximum was undefined.
    UndefinedOrder,
    /// A policy rejected a non-finite value. The index is relative to the
    /// input iterator, or to the summary lane for an axis operation.
    NonFiniteValue {
        /// Position of the rejected value.
        index: usize,
        /// Kind of non-finite value encountered.
        value: NonFiniteValue,
    },
}

impl fmt::Display for SummaryStatisticsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SummaryStatisticsError::EmptyInput => write!(f, "Empty input."),
            SummaryStatisticsError::UndefinedOrder => {
                write!(f, "Undefined ordering between a tested pair of values.")
            }
            SummaryStatisticsError::NonFiniteValue { index, value } => {
                write!(
                    f,
                    "{} at index {} is not permitted by the numeric policy.",
                    value, index
                )
            }
        }
    }
}

impl Error for SummaryStatisticsError {}

impl From<EmptyInput> for SummaryStatisticsError {
    fn from(_: EmptyInput) -> Self {
        SummaryStatisticsError::EmptyInput
    }
}

/// An error computing a minimum/maximum value.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum MinMaxError {
    /// The input was empty.
    EmptyInput,
    /// The ordering between a tested pair of values was undefined.
    UndefinedOrder,
}

impl fmt::Display for MinMaxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MinMaxError::EmptyInput => write!(f, "Empty input."),
            MinMaxError::UndefinedOrder => {
                write!(f, "Undefined ordering between a tested pair of values.")
            }
        }
    }
}

impl Error for MinMaxError {}

impl From<EmptyInput> for MinMaxError {
    fn from(_: EmptyInput) -> MinMaxError {
        MinMaxError::EmptyInput
    }
}

/// An error used by methods and functions that take two arrays as argument and
/// expect them to have exactly the same shape
/// (e.g. `ShapeMismatch` is raised when `a.shape() == b.shape()` evaluates to `False`).
#[derive(Clone, Debug, PartialEq)]
pub struct ShapeMismatch {
    pub first_shape: Vec<usize>,
    pub second_shape: Vec<usize>,
}

impl fmt::Display for ShapeMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Array shapes do not match: {:?} and {:?}.",
            self.first_shape, self.second_shape
        )
    }
}

impl Error for ShapeMismatch {}

/// An error for methods that take multiple non-empty array inputs.
#[derive(Clone, Debug, PartialEq)]
pub enum MultiInputError {
    /// One or more of the arrays were empty.
    EmptyInput,
    /// The arrays did not have the same shape.
    ShapeMismatch(ShapeMismatch),
}

impl MultiInputError {
    /// Returns whether `self` is the `EmptyInput` variant.
    pub fn is_empty_input(&self) -> bool {
        match self {
            MultiInputError::EmptyInput => true,
            _ => false,
        }
    }

    /// Returns whether `self` is the `ShapeMismatch` variant.
    pub fn is_shape_mismatch(&self) -> bool {
        match self {
            MultiInputError::ShapeMismatch(_) => true,
            _ => false,
        }
    }
}

impl fmt::Display for MultiInputError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MultiInputError::EmptyInput => write!(f, "Empty input."),
            MultiInputError::ShapeMismatch(e) => write!(f, "Shape mismatch: {}", e),
        }
    }
}

impl Error for MultiInputError {}

impl From<EmptyInput> for MultiInputError {
    fn from(_: EmptyInput) -> Self {
        MultiInputError::EmptyInput
    }
}

impl From<ShapeMismatch> for MultiInputError {
    fn from(err: ShapeMismatch) -> Self {
        MultiInputError::ShapeMismatch(err)
    }
}

/// An error computing a quantile.
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum QuantileError {
    /// The input was empty.
    EmptyInput,
    /// The `q` was not between `0.` and `1.` (inclusive).
    InvalidQuantile(N64),
}

impl fmt::Display for QuantileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            QuantileError::EmptyInput => write!(f, "Empty input."),
            QuantileError::InvalidQuantile(q) => {
                write!(f, "{:} is not between 0. and 1. (inclusive).", q)
            }
        }
    }
}

impl Error for QuantileError {}

impl From<EmptyInput> for QuantileError {
    fn from(_: EmptyInput) -> QuantileError {
        QuantileError::EmptyInput
    }
}
