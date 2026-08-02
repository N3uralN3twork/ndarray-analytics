use approx::assert_abs_diff_eq;
use ndarray::{arr2, array};
use ndarray_stats::{
    errors::{StatisticalError, StatisticalOperation},
    policies::NumericPolicy,
    CorrelationExt, DeviationExt, EntropyExt, SummaryStatisticsExt,
};

#[test]
fn omission_is_shared_by_means_moments_and_weighted_reductions() {
    let data = array![1.0, f64::NAN, 3.0];
    let weights = array![1.0, f64::NAN, 1.0];
    let policy = NumericPolicy::omit_missing();

    assert_eq!(data.mean_with_policy(policy).unwrap(), 2.0);
    assert_eq!(data.raw_moment_with_policy(2, policy).unwrap(), 5.0);
    assert_eq!(data.central_moment_with_policy(2, policy).unwrap(), 1.0);
    assert_eq!(
        data.weighted_sum_with_policy(&weights, policy).unwrap(),
        4.0
    );
    assert_eq!(
        data.weighted_mean_with_policy(&weights, policy).unwrap(),
        2.0
    );
}

#[test]
fn omission_is_shared_by_entropy_and_deviations() {
    let data = array![0.5, f64::NAN, 0.5];
    let other = array![0.5, 0.25, 0.25];
    let policy = NumericPolicy::omit_missing();

    assert_abs_diff_eq!(data.entropy_with_policy(policy).unwrap(), 2f64.ln());
    assert_eq!(
        array![1.0, f64::NAN, 3.0]
            .count_eq_with_policy(&array![1.0, 2.0, 2.0], policy)
            .unwrap(),
        1
    );
    assert_eq!(
        array![1.0, f64::NAN, 3.0]
            .sq_l2_dist_with_policy(&array![1.0, 2.0, 2.0], policy)
            .unwrap(),
        1.0
    );
    assert!(data.kl_divergence_with_policy(&other, policy).is_ok());
}

#[test]
fn covariance_uses_listwise_policy_and_preserves_correlation() {
    let data = arr2(&[[1.0, f64::NAN, 3.0], [1.0, 2.0, 3.0]]);
    let policy = NumericPolicy::omit_missing();

    let covariance = data.cov_with_policy(0.0, policy).unwrap();
    assert_abs_diff_eq!(covariance[[0, 0]], 1.0, epsilon = 1e-12);
    assert_abs_diff_eq!(covariance[[0, 1]], 1.0, epsilon = 1e-12);
    assert_abs_diff_eq!(
        data.pearson_correlation_with_policy(policy).unwrap()[[0, 1]],
        1.0,
        epsilon = 1e-12
    );
}

#[test]
fn rejection_reports_operation_lane_and_original_index() {
    let data = arr2(&[[1.0, f64::NAN], [2.0, 3.0]]);
    let error = data
        .cov_with_policy(0.0, NumericPolicy::reject_non_finite())
        .unwrap_err();

    assert_eq!(
        error,
        StatisticalError::NonFiniteValue {
            context: crate_context(StatisticalOperation::Covariance, 1, 0, 1),
            value: ndarray_stats::errors::NonFiniteValue::Nan,
        }
    );
}

#[test]
fn infinity_remains_distinct_from_missing_values() {
    let error = array![1.0, f64::INFINITY]
        .mean_with_policy(NumericPolicy::reject_non_finite())
        .unwrap_err();
    assert!(matches!(
        error,
        StatisticalError::NonFiniteValue {
            context,
            value: ndarray_stats::errors::NonFiniteValue::PositiveInfinity,
        } if context.operation == StatisticalOperation::Mean && context.index == Some(1)
    ));
}

fn crate_context(
    operation: StatisticalOperation,
    axis: usize,
    lane: usize,
    index: usize,
) -> ndarray_stats::errors::StatisticalErrorContext {
    ndarray_stats::errors::StatisticalErrorContext::axis_lane(operation, axis, lane)
        .with_index(index)
}
