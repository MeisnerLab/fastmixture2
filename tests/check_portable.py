"""Check installed portable scalar and SIMD kernels."""

__author__ = "Jonas Meisner"

import argparse
import unittest
from pathlib import Path

from fastmixture2.main import setThreads


### Validate the selected CPU path before loading numerical tests
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simd", type=int, choices=(0, 1), required=True)
    parser.add_argument("--check-only", action="store_true", help="Only check SIMD dispatch")
    args = parser.parse_args()
    setThreads(1)

    import fastmixture2
    from fastmixture2 import sqp, svd

    package = Path(fastmixture2.__file__).resolve()
    if package.is_relative_to(Path(__file__).resolve().parents[1] / "fastmixture2"):
        raise RuntimeError("Install the built wheel before checking portable dispatch")
    expected = bool(args.simd)
    selected = bool(svd.PACKED_SIMD), bool(sqp.PACKED_SIMD)
    if selected != (expected, expected):
        raise RuntimeError(f"Expected packed SIMD {args.simd}, got SVD/SQP {selected}")
    print(f"Installed package: {package}", flush=True)
    print(f"Packed SIMD: {args.simd}", flush=True)
    if args.check_only:
        return
    names = (
        "test_adversarial_io.AdversarialIoTest.test_adversarial_beagle_numbers_are_rejected",
        "test_bootstrap.BootstrapTest.test_weighted_bootstrap_map_matches_materialized_markers",
        "test_genotypes.GenotypesTest.test_specialized_and_generic_em_maps_match_reference",
        "test_genotypes.GenotypesTest.test_packed_frequency_tables_cover_all_bytes_and_tails",
        "test_genotypes.GenotypesTest.test_weighted_counts_cover_unaligned_rows_and_vector_tails",
        "test_genotypes.GenotypesTest.test_specialized_and_generic_likelihood_match_reference",
<<<<<<< HEAD
        "test_numerical_equivalence.CpuEquivalenceTest.test_grouped_called_scores_preserve_tiny_products",
        "test_numerical_equivalence.CpuEquivalenceTest.test_grouped_called_scores_cover_bytes_fold_masks_and_block_tails",
        "test_likelihoods.LikelihoodsTest.test_third_likelihood_is_validated_and_signed_zero_is_canonical",
        "test_likelihoods.LikelihoodsTest.test_vector_scores_match_reference_at_sample_tails_and_bounds",
        "test_genotypes.GenotypesTest.test_packed_svd_decoder_covers_all_bytes_and_sample_tails",
        "test_genotypes.GenotypesTest.test_packed_svd_decoder_preserves_simd_tails_unaligned_rows_and_zero_signs",
        "test_genotypes.GenotypesTest.test_packed_float64_decoder_matches_float32_bits_and_tile_offsets",
        "test_svd_products.SvdProductsTest.test_projection_matches_dense_reference_and_allele_flips",
        "test_initialization.InitializationTest.test_marker_plans_cover_small_panels_tails_and_large_indices",
        "test_sample_subset.SampleStorageTest.test_all_codes_tails_and_partitioned_rows_match_reference",
        "test_sample_subset.SampleStorageTest.test_likelihood_samples_match_reference_in_memory_and_mapped",
        "test_cpu_scaling.CpuScalingTest.test_full_likelihood_em_matches_extended_precision_posteriors",
        "test_cpu_em.CpuEmTest.test_blas_maps_match_extended_precision_posteriors",
        "test_cpu_em.CpuEmTest.test_packed_bytes_and_shifted_sample_spans_match_posteriors",
        "test_cpu_em.CpuEmTest.test_partitioned_maps_reuse_scratch_with_both_tile_tails",
        "test_cpu_scaling.BlasTest.test_called_statistics_cover_packed_bytes_offsets_and_scored_tails",
=======
        (
            "test_numerical_equivalence.CpuEquivalenceTest."
            "test_grouped_called_scores_preserve_tiny_products"
        ),
        (
            "test_numerical_equivalence.CpuEquivalenceTest."
            "test_grouped_called_scores_cover_bytes_fold_masks_and_block_tails"
        ),
        (
            "test_likelihoods.LikelihoodsTest."
            "test_third_likelihood_is_validated_and_signed_zero_is_canonical"
        ),
        (
            "test_likelihoods.LikelihoodsTest."
            "test_vector_scores_match_reference_at_sample_tails_and_bounds"
        ),
        (
            "test_genotypes.GenotypesTest."
            "test_packed_svd_decoder_preserves_simd_tails_unaligned_rows_and_zero_signs"
        ),
        (
            "test_genotypes.GenotypesTest."
            "test_packed_float64_decoder_matches_float32_bits_and_tile_offsets"
        ),
        "test_genotypes.GenotypesTest.test_projection_fixed_text_matches_numpy_rounding",
        (
            "test_initialization.SvdProductsTest."
            "test_projection_matches_dense_reference_and_allele_flips"
        ),
        (
            "test_initialization.SvdProductsTest."
            "test_likelihood_products_and_projection_match_dense_algebra"
        ),
        (
            "test_sample_subset.SampleStorageTest."
            "test_all_codes_tails_and_partitioned_rows_match_reference"
        ),
        (
            "test_sample_subset.SampleStorageTest."
            "test_likelihood_samples_match_reference_in_memory_and_mapped"
        ),
        (
            "test_cpu_scaling.CpuScalingTest."
            "test_full_likelihood_em_matches_extended_precision_posteriors"
        ),
        "test_cpu_scaling.CpuEmTest.test_blas_maps_match_extended_precision_posteriors",
        "test_cpu_scaling.CpuEmTest.test_packed_bytes_and_shifted_sample_spans_match_posteriors",
        "test_cpu_scaling.CpuEmTest.test_partitioned_maps_reuse_scratch_with_both_tile_tails",
        (
            "test_cpu_scaling.BlasTest."
            "test_called_statistics_cover_packed_bytes_offsets_and_scored_tails"
        ),
>>>>>>> 1c38f91 (fastest, best, strongest)
        "test_cpu_scaling.BlasTest.test_wide_called_tiles_match_reference_with_two_threads",
        "test_cpu_scaling.BlasTest.test_called_statistics_match_float64_algebra_at_clipped_bounds",
        (
            "test_cpu_scaling.BlasTest."
            "test_signed_likelihood_statistics_match_float64_algebra_with_fold_masks"
        ),
        (
            "test_cpu_scaling.BlasTest."
            "test_likelihood_freq_simd_matches_reference_across_tails_and_flat_rows"
        ),
        "test_cpu_scaling.BlasTest.test_mixed_called_statistics_preserve_exact_scoring",
        "test_cpu_scaling.BlasTest.test_mixed_likelihood_statistics_match_reference_and_boundaries",
        (
            "test_cpu_scaling.BlasTest."
            "test_called_loglike_detects_nan_and_updateBlas_honors_tight_limit"
        ),
        (
            "test_cpu_scaling.BlasTest."
            "test_blocked_gemm_loglike_matches_reference_across_modes_and_tails"
        ),
        "test_cpu_scaling.BlasTest.test_high_k_mixed_sqp_and_slab_q_match_reference",
        (
            "test_optimizers.SqpScoringTest."
            "test_scoring_preserves_statistics_and_matches_exact_objective"
        ),
        (
            "test_numerical_equivalence.CpuEquivalenceTest."
            "test_sqp_p_step_matches_dense_quadratic_solution"
        ),
        "test_genotypes.WriterTest.test_fixed_text_preserves_half_even_ties_and_neighbors",
    )
    suite = unittest.defaultTestLoader.loadTestsFromNames(names)
    result = unittest.TextTestRunner(verbosity=2, buffer=True).run(suite)
    raise SystemExit(not result.wasSuccessful() or bool(result.skipped))


if __name__ == "__main__":
    main()
