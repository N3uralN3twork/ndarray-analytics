use approx::assert_abs_diff_eq;
use ndarray::{arr2, array, Axis};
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

#[test]
fn policy_summary_methods_cover_scalar_and_axis_weighted_results() {
    let data = array![1.0, f64::NAN, 3.0];
    let weights = array![1.0, f64::NAN, 1.0];
    let policy = NumericPolicy::omit_missing();

    assert_abs_diff_eq!(
        data.harmonic_mean_with_policy(policy).unwrap(),
        1.5,
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        data.geometric_mean_with_policy(policy).unwrap(),
        3.0f64.sqrt(),
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        data.raw_moments_with_policy(2, policy).unwrap()[2],
        5.0,
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        data.central_moments_with_policy(2, policy).unwrap()[2],
        1.0,
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        data.standardized_moments_with_policy(2, policy).unwrap()[2],
        1.0,
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        data.skewness_with_policy(policy).unwrap(),
        0.0,
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        data.kurtosis_with_policy(policy).unwrap(),
        1.0,
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        data.weighted_var_with_policy(&weights, 0.0, policy)
            .unwrap(),
        1.0,
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        data.weighted_std_with_policy(&weights, 0.0, policy)
            .unwrap(),
        1.0,
        epsilon = 1e-12
    );

    let matrix = arr2(&[[1.0, f64::NAN, 3.0], [4.0, 5.0, 6.0]]);
    let axis_weights = array![1.0, 2.0, 1.0];
    let means = matrix
        .weighted_mean_axis_with_policy(Axis(1), &axis_weights, policy)
        .unwrap();
    let sums = matrix
        .weighted_sum_axis_with_policy(Axis(1), &axis_weights, policy)
        .unwrap();
    let variances = matrix
        .weighted_var_axis_with_policy(Axis(1), &axis_weights, 0.0, policy)
        .unwrap();
    let standard_deviations = matrix
        .weighted_std_axis_with_policy(Axis(1), &axis_weights, 0.0, policy)
        .unwrap();

    assert_abs_diff_eq!(means, array![2.0, 5.0], epsilon = 1e-12);
    assert_abs_diff_eq!(sums, array![4.0, 20.0], epsilon = 1e-12);
    assert_abs_diff_eq!(variances, array![1.0, 0.5], epsilon = 1e-12);
    assert_abs_diff_eq!(
        standard_deviations,
        array![1.0, 0.5f64.sqrt()],
        epsilon = 1e-12
    );
}

#[test]
fn policy_rank_and_entropy_methods_cover_omitted_observations() {
    let data = arr2(&[[1.0, f64::NAN, 3.0], [2.0, 4.0, 6.0]]);
    let policy = NumericPolicy::omit_missing();

    let spearman = data.spearman_correlation_with_policy(policy).unwrap();
    let kendall = data.kendall_tau_with_policy(policy).unwrap();
    assert_abs_diff_eq!(spearman[[0, 1]], 1.0, epsilon = 1e-12);
    assert_abs_diff_eq!(kendall[[0, 1]], 1.0, epsilon = 1e-12);

    let p = array![0.5, f64::NAN, 0.5];
    let q = array![0.5, 0.25, 0.25];
    let expected_cross_entropy = -(0.5 * 0.5f64.ln() + 0.5 * 0.25f64.ln());
    assert_abs_diff_eq!(
        p.cross_entropy_with_policy(&q, policy).unwrap(),
        expected_cross_entropy,
        epsilon = 1e-12
    );
}

#[test]
fn policy_deviations_fold_without_changing_omission_semantics() {
    let first = array![1.0, f64::NAN, 3.0];
    let second = array![1.0, 2.0, 2.0];
    let policy = NumericPolicy::omit_missing();

    assert_eq!(first.count_eq_with_policy(&second, policy).unwrap(), 1);
    assert_eq!(first.count_neq_with_policy(&second, policy).unwrap(), 1);
    assert_abs_diff_eq!(
        first.sq_l2_dist_with_policy(&second, policy).unwrap(),
        1.0,
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        first.l2_dist_with_policy(&second, policy).unwrap(),
        1.0,
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        first.l1_dist_with_policy(&second, policy).unwrap(),
        1.0,
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        first.linf_dist_with_policy(&second, policy).unwrap(),
        1.0,
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        first.mean_abs_err_with_policy(&second, policy).unwrap(),
        0.5,
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        first.mean_sq_err_with_policy(&second, policy).unwrap(),
        0.5,
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        first.root_mean_sq_err_with_policy(&second, policy).unwrap(),
        0.5f64.sqrt(),
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        first
            .peak_signal_to_noise_ratio_with_policy(&second, 1.0, policy)
            .unwrap(),
        10.0 * (2.0f64).log10(),
        epsilon = 1e-12
    );
}

#[test]
fn policy_reports_empty_and_invalid_degrees_of_freedom_consistently() {
    let all_missing = array![f64::NAN, f64::NAN];
    let other = array![1.0, 2.0];
    let empty_eq = all_missing
        .count_eq_with_policy(&other, NumericPolicy::omit_missing())
        .unwrap_err();
    assert!(matches!(
        empty_eq,
        StatisticalError::EmptyInput { context }
            if context.operation == StatisticalOperation::Deviation
    ));
    let empty_neq = all_missing
        .count_neq_with_policy(&other, NumericPolicy::omit_missing())
        .unwrap_err();
    assert!(matches!(
        empty_neq,
        StatisticalError::EmptyInput { context }
            if context.operation == StatisticalOperation::Deviation
    ));

    let data = array![1.0, 2.0];
    let invalid_covariance = data
        .into_shape_with_order((1, 2))
        .unwrap()
        .cov_with_policy(f64::NAN, NumericPolicy::propagate())
        .unwrap_err();
    assert!(matches!(
        invalid_covariance,
        StatisticalError::InvalidDegreesOfFreedom { context }
            if context.operation == StatisticalOperation::Covariance
    ));

    let invalid_variance = array![1.0, 2.0]
        .weighted_var_with_policy(&array![1.0, 1.0], f64::NAN, NumericPolicy::propagate())
        .unwrap_err();
    assert!(matches!(
        invalid_variance,
        StatisticalError::InvalidDegreesOfFreedom { context }
            if context.operation == StatisticalOperation::WeightedVariance
    ));

    let invalid_standard_deviation = array![1.0, 2.0]
        .weighted_std_with_policy(&array![1.0, 1.0], f64::NAN, NumericPolicy::propagate())
        .unwrap_err();
    assert!(matches!(
        invalid_standard_deviation,
        StatisticalError::InvalidDegreesOfFreedom { context }
            if context.operation == StatisticalOperation::WeightedStandardDeviation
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
