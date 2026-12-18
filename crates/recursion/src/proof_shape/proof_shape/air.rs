use std::{array::from_fn, borrow::Borrow, sync::Arc};

use itertools::fold;
use openvm_circuit_primitives::{
    encoder::Encoder,
    utils::{and, not, or, select},
    ColumnsAir, SubAir,
};
use openvm_recursion_circuit_derive::AlignedBorrow;
use openvm_stark_backend::{
    interaction::InteractionBuilder, BaseAirWithPublicValues, PartitionedBaseAir,
};
use openvm_stark_sdk::config::baby_bear_poseidon2::DIGEST_SIZE;
use p3_air::{Air, AirBuilder, BaseAir};
use p3_field::{Field, PrimeCharacteristicRing, PrimeField32};
use p3_matrix::Matrix;

use crate::{
    bus::{
        AirPresenceBus, AirPresenceBusMessage, AirShapeBus, AirShapeBusMessage, AirShapeProperty,
        CachedCommitBus, CachedCommitBusMessage, CommitmentsBus, CommitmentsBusMessage,
        Eq3bShapeBus, Eq3bShapeMessage, EqNsNLogupMaxBus, EqNsNLogupMaxMessage,
        ExpressionClaimNMaxBus, ExpressionClaimNMaxMessage, FractionFolderInputBus,
        FractionFolderInputMessage, GkrModuleBus, GkrModuleMessage, HyperdimBus,
        HyperdimBusMessage, LiftedHeightsBus, LiftedHeightsBusMessage, NLiftBus, NLiftMessage,
        PreHashBus, PreHashMessage, TranscriptBus, TranscriptBusMessage,
    },
    primitives::bus::{
        PowerCheckerBus, PowerCheckerBusMessage, RangeCheckerBus, RangeCheckerBusMessage,
    },
    proof_shape::{
        bus::{
            NumPublicValuesBus, NumPublicValuesMessage, ProofShapePermutationBus,
            ProofShapePermutationMessage, StartingTidxBus, StartingTidxMessage,
        },
        AirMetadata,
    },
    subairs::nested_for_loop::{NestedForLoopIoCols, NestedForLoopSubAir},
};

#[repr(C)]
#[derive(AlignedBorrow, Debug)]
pub struct ProofShapeCols<F, const NUM_LIMBS: usize> {
    pub proof_idx: F,
    pub is_valid: F,
    pub is_first: F,
    pub is_last: F,

    pub sorted_idx: F,

    /// Log2 trace height when `is_present`; has a special use on summary row (when `is_last`).
    pub log_height: F,
    /// When `is_present`, constrained to equal `log_height - l_skip < 0 ? 1 : 0`.
    pub n_sign_bit: F,

    // First possible tidx and non-main cidx of the current AIR
    pub starting_tidx: F,
    pub starting_cidx: F,

    // Columns that may be read from the transcript. Note that cached_commits is also read
    // from the transcript.
    pub is_present: F,

    /// Constrained to `2^log_height` when `is_present`; has a special use on summary row.
    pub height: F,
    /// Indicates whether if this trace's height is equal to the next row's.
    pub is_height_equal_to_next: F,

    /// Number of present AIRs so far.
    pub num_present: F,

    // The total number of interactions over all traces needs to fit in a single field element,
    // so we assume that it only requires INTERACTIONS_LIMBS (4) limbs to store.
    //
    // To constrain the correctness of n_logup, we ensure that `total_interactions_limbs` has
    // _exactly_ `CELLS_LIMBS * LIMB_BITS - (l_skip + n_logup)` leading zeroes. We do this by
    // a) recording the most significant non-zero limb i and b) making sure
    // total_interaction_limbs[i] * 2^{the number of remaining leading zeroes} is within [0,
    // 256).
    //
    // To constrain that the total number of interactions over all traces is less than the
    // max interactions set in the vk, we record the most significant limb at which the max
    // limb decomposition and total_interactions_limbs differ. The difference between those
    // two limbs is then range checked to be within [1, 256).
    pub lifted_height_limbs: [F; NUM_LIMBS],
    pub num_interactions_limbs: [F; NUM_LIMBS],
    pub total_interactions_limbs: [F; NUM_LIMBS],

    /// The maximum hypercube dimension across all present AIR traces, or zero. Computed a
    /// max(0, n0, n1, ...) where ni = log_height_i - l_skip for each present trace.
    pub n_max: F,
    pub is_n_max_greater: F,
    pub n_logup: F,

    pub num_air_id_lookups: F,
}

// Variable-length columns are stored at the end
pub struct ProofShapeVarCols<'a, F> {
    pub idx_flags: &'a [F],                     // [F; IDX_FLAGS]
    pub cached_commits: &'a [[F; DIGEST_SIZE]], // [[F; DIGEST_SIZE]; MAX_CACHED]
}

pub struct ProofShapeVarColsMut<'a, F> {
    pub idx_flags: &'a mut [F],                     // [F; IDX_FLAGS]
    pub cached_commits: &'a mut [[F; DIGEST_SIZE]], // [[F; DIGEST_SIZE]; MAX_CACHED]
}

/// AIR for verifying the proof shape (trace heights, widths, commitments) of a child proof
/// within the recursion circuit.
///
/// ## Trace-height Constraint Enforcement
///
/// The verifier must enforce the child VK's linear trace-height constraints.
///
/// ```text
/// total_interactions = sum_i(num_interactions[i] * lifted_height[i])
/// ```
///
/// where `lifted_height[i] = max(trace_height[i], 2^l_skip)`.
///
/// This AIR accumulates `total_interactions` across rows and, on the summary (`is_last`) row,
/// constrains:
///
/// ```text
/// total_interactions < max_interaction_count
/// ```
///
/// The bound is enforced via a limb-decomposed comparison (see `eval` on `is_last`).
///
/// [`VerifierSubCircuit::new_with_options`](crate::system::VerifierSubCircuit::new_with_options)
/// also asserts at verifier-circuit construction time that every `LinearConstraint` in the child
/// VK's `trace_height_constraints` is implied by this bound. Otherwise, construction fails.
pub struct ProofShapeAir<const NUM_LIMBS: usize, const LIMB_BITS: usize> {
    // Parameters derived from vk
    pub per_air: Vec<AirMetadata>,
    pub l_skip: usize,
    pub min_cached_idx: usize,
    pub max_cached: usize,
    pub commit_mult: usize,
    /// Threshold for the in-circuit summary-row check:
    /// `sum_i(num_interactions[i] * lifted_height[i]) < max_interaction_count`.
    pub max_interaction_count: u32,

    // Primitives
    pub idx_encoder: Arc<Encoder>,
    pub range_bus: RangeCheckerBus,
    pub pow_bus: PowerCheckerBus,

    // Internal buses
    pub permutation_bus: ProofShapePermutationBus,
    pub starting_tidx_bus: StartingTidxBus,
    pub num_pvs_bus: NumPublicValuesBus,

    // Inter-module buses
    pub gkr_module_bus: GkrModuleBus,
    pub air_shape_bus: AirShapeBus,
    pub air_presence_bus: AirPresenceBus,
    pub expression_claim_n_max_bus: ExpressionClaimNMaxBus,
    pub fraction_folder_input_bus: FractionFolderInputBus,
    pub hyperdim_bus: HyperdimBus,
    pub lifted_heights_bus: LiftedHeightsBus,
    pub commitments_bus: CommitmentsBus,
    pub transcript_bus: TranscriptBus,
    pub n_lift_bus: NLiftBus,
    pub eq_n_logup_n_max_bus: EqNsNLogupMaxBus,
    pub eq_3b_shape_bus: Eq3bShapeBus,

    // For continuations
    pub cached_commit_bus: CachedCommitBus,
    pub pre_hash_bus: PreHashBus,
    pub continuations_enabled: bool,
}

impl<F, const NUM_LIMBS: usize, const LIMB_BITS: usize> BaseAir<F>
    for ProofShapeAir<NUM_LIMBS, LIMB_BITS>
{
    fn width(&self) -> usize {
        ProofShapeCols::<F, NUM_LIMBS>::width()
            + self.idx_encoder.width()
            + self.max_cached * DIGEST_SIZE
    }
}
impl<F, const NUM_LIMBS: usize, const LIMB_BITS: usize> BaseAirWithPublicValues<F>
    for ProofShapeAir<NUM_LIMBS, LIMB_BITS>
{
}
impl<F, const NUM_LIMBS: usize, const LIMB_BITS: usize> PartitionedBaseAir<F>
    for ProofShapeAir<NUM_LIMBS, LIMB_BITS>
{
}
// No columns provided: width is dynamic — `ProofShapeCols` plus encoder flags plus
// `max_cached * DIGEST_SIZE` cached commit columns.
impl<const NUM_LIMBS: usize, const LIMB_BITS: usize> ColumnsAir
    for ProofShapeAir<NUM_LIMBS, LIMB_BITS>
{
}

impl<const NUM_LIMBS: usize, const LIMB_BITS: usize, AB: AirBuilder + InteractionBuilder> Air<AB>
    for ProofShapeAir<NUM_LIMBS, LIMB_BITS>
where
    AB::F: PrimeField32,
{
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();

        let (local, next) = (
            main.row_slice(0).expect("window should have two elements"),
            main.row_slice(1).expect("window should have two elements"),
        );
        let const_width = ProofShapeCols::<AB::Var, NUM_LIMBS>::width();

        let localv = borrow_var_cols::<AB::Var>(
            &local[const_width..],
            self.idx_encoder.width(),
            self.max_cached,
        );
        let nextv = borrow_var_cols::<AB::Var>(
            &next[const_width..],
            self.idx_encoder.width(),
            self.max_cached,
        );
        let local: &ProofShapeCols<AB::Var, NUM_LIMBS> = (*local)[..const_width].borrow();
        let next: &ProofShapeCols<AB::Var, NUM_LIMBS> = (*next)[..const_width].borrow();

        self.idx_encoder.eval(builder, localv.idx_flags);
        builder
            .when(local.is_valid)
            .assert_one(self.idx_encoder.is_valid::<AB>(localv.idx_flags));

        NestedForLoopSubAir::<1> {}.eval(
            builder,
            (
                NestedForLoopIoCols {
                    is_enabled: local.is_valid + local.is_last,
                    counter: [local.proof_idx.into()],
                    is_first: [local.is_first.into()],
                },
                NestedForLoopIoCols {
                    is_enabled: next.is_valid + next.is_last,
                    counter: [next.proof_idx.into()],
                    is_first: [next.is_first.into()],
                },
            ),
        );
        builder
            .when(and(local.is_valid, not(local.is_last)))
            .assert_eq(local.proof_idx, next.proof_idx);

        builder.assert_bool(local.is_present);
        builder.when(local.is_present).assert_one(local.is_valid);
        builder
            .when(local.is_valid)
            .assert_eq(local.n_logup, next.n_logup);

        builder
            .when(local.is_first)
            .assert_eq(local.is_present, local.num_present);
        builder.when(local.is_valid).assert_eq(
            local.num_present + next.is_present * next.is_valid,
            next.num_present,
        );

        ///////////////////////////////////////////////////////////////////////////////////////////
        // VK FIELD SELECTION
        ///////////////////////////////////////////////////////////////////////////////////////////
        let mut num_interactions_per_row = [AB::Expr::ZERO; NUM_LIMBS];

        // Select values for TranscriptBus
        let mut is_required = AB::Expr::ZERO;
        let mut is_min_cached = AB::Expr::ZERO;
        let mut has_preprocessed = AB::Expr::ZERO;
        let mut cached_present = vec![AB::Expr::ZERO; self.max_cached];

        // Select AIR idx + other values for AirShapeBus
        let mut air_idx = AB::Expr::ZERO;
        let mut num_interactions = AB::Expr::ZERO;
        let mut need_rot = AB::Expr::ZERO;

        // Select next AIR idx to ensure sortedness between traces with the same height
        let mut next_air_idx = AB::Expr::ZERO;

        // Select values for LiftedHeightsBus
        let mut main_common_width = AB::Expr::ZERO;
        let mut preprocessed_stacked_width = AB::Expr::ZERO;
        let mut cached_widths = vec![AB::Expr::ZERO; self.max_cached];

        // Select values for CommitmentsBus
        let mut preprocessed_commit = [AB::Expr::ZERO; DIGEST_SIZE];

        // Select values for NumPublicValuesBus
        let mut num_pvs = AB::Expr::ZERO;
        let mut has_pvs = AB::Expr::ZERO;

        // Select values for CachedCommitBus
        let mut current_air_found = AB::Expr::ZERO;
        let mut global_cached_start_idx = AB::Expr::ZERO;

        for (i, air_data) in self.per_air.iter().enumerate() {
            // We keep a running tally of how many transcript reads there should be up to any
            // given point, and use that to constrain initial_tidx
            let is_current_air = self.idx_encoder.get_flag_expr::<AB>(i, localv.idx_flags);
            let mut when_current = builder.when(is_current_air.clone());

            air_idx += is_current_air.clone() * AB::F::from_usize(i);
            need_rot += is_current_air.clone() * AB::F::from_bool(air_data.need_rot);
            main_common_width += is_current_air.clone() * AB::F::from_usize(air_data.main_width);

            if air_data.num_public_values != 0 {
                has_pvs += is_current_air.clone();
            }
            num_pvs += is_current_air.clone() * AB::F::from_usize(air_data.num_public_values);

            // Select the next AIR idx
            let next_is_current_air = self.idx_encoder.get_flag_expr::<AB>(i, nextv.idx_flags);
            next_air_idx += next_is_current_air * AB::F::from_usize(i);

            // Select number of interactions for use later in the AIR and constrain that the
            // num_interactions_per_row limb decomposition is correct.
            num_interactions +=
                is_current_air.clone() * AB::F::from_usize(air_data.num_interactions);

            for (i, &limb) in decompose_f::<AB::F, NUM_LIMBS, LIMB_BITS>(air_data.num_interactions)
                .iter()
                .enumerate()
            {
                num_interactions_per_row[i] += is_current_air.clone() * limb;
            }

            if air_data.is_required {
                is_required += is_current_air.clone();
                when_current.assert_one(local.is_present);
            }

            if i == self.min_cached_idx {
                is_min_cached += is_current_air.clone();
            }

            if let Some(preprocessed) = &air_data.preprocessed_data {
                // The preprocessed trace fixes the height of a present AIR. An absent optional
                // AIR has `log_height = 0` (constrained below), so the height is only enforced
                // when `is_present`.
                when_current.assert_eq(
                    local.log_height,
                    local.is_present
                        * AB::Expr::from_usize(
                            self.l_skip.wrapping_add_signed(preprocessed.hypercube_dim),
                        ),
                );
                has_preprocessed += is_current_air.clone();

                preprocessed_stacked_width += is_current_air.clone()
                    * AB::F::from_usize(air_data.preprocessed_width.unwrap());
                (0..DIGEST_SIZE).for_each(|didx| {
                    preprocessed_commit[didx] += is_current_air.clone()
                        * AB::F::from_u32(preprocessed.commit[didx].as_canonical_u32());
                });
            }

            current_air_found += is_current_air.clone();
            let global_cached_idx_increment = not::<AB::Expr>(current_air_found.clone());

            for (cached_idx, width) in air_data.cached_widths.iter().enumerate() {
                cached_present[cached_idx] += is_current_air.clone();
                cached_widths[cached_idx] += is_current_air.clone() * AB::Expr::from_usize(*width);
                global_cached_start_idx += global_cached_idx_increment.clone();
            }
        }

        ///////////////////////////////////////////////////////////////////////////////////////////
        // PERMUTATION AND SORTING
        ///////////////////////////////////////////////////////////////////////////////////////////
        builder.when(local.is_first).assert_zero(local.sorted_idx);
        builder
            .when(next.sorted_idx)
            .assert_eq(local.sorted_idx, next.sorted_idx - AB::F::ONE);

        self.permutation_bus.send(
            builder,
            local.proof_idx,
            ProofShapePermutationMessage {
                idx: local.sorted_idx,
            },
            local.is_valid,
        );

        self.permutation_bus.receive(
            builder,
            local.proof_idx,
            ProofShapePermutationMessage {
                idx: air_idx.clone(),
            },
            local.is_valid,
        );

        builder
            .when(and(not(local.is_present), local.is_valid))
            .assert_zero(local.height);
        builder
            .when(and(not(local.is_present), local.is_valid))
            .assert_zero(local.log_height);

        // Constrain local.height == next.height when is_height_equal_to_next is 1, and that
        // is_height_equal_to_next is 0 for the last AIR
        let is_valid_transition = and(local.is_valid, not(next.is_last));

        builder.assert_bool(local.is_height_equal_to_next);
        builder
            .when(local.is_height_equal_to_next)
            .assert_one(is_valid_transition.clone());
        builder
            .when(local.is_height_equal_to_next)
            .assert_eq(local.height, next.height);

        // If is_height_equal_to_next == 0, ensure local.height > next.height by constraining
        // local_rank > next_rank. By definition rank == 0 for non-present AIRs and rank > 0
        // for present ones.
        let local_rank = local.log_height + local.is_present;
        let next_rank = next.log_height + next.is_present;

        self.range_bus.lookup_key(
            builder,
            RangeCheckerBusMessage {
                value: local_rank - next_rank - AB::Expr::ONE,
                max_bits: AB::Expr::from_usize(5),
            },
            is_valid_transition.clone() * not(local.is_height_equal_to_next),
        );

        // If is_height_equal_to_next == 1, constrain that local.air_idx < next.air_idx. Note
        // this means that the gap between air indices cannot exceed 2^8 - 1.
        self.range_bus.lookup_key(
            builder,
            RangeCheckerBusMessage {
                value: next_air_idx - air_idx.clone() - AB::Expr::ONE,
                max_bits: AB::Expr::from_usize(8),
            },
            local.is_height_equal_to_next,
        );

        ///////////////////////////////////////////////////////////////////////////////////////////
        // TRANSCRIPT OBSERVATIONS
        ///////////////////////////////////////////////////////////////////////////////////////////
        let is_first_idx = self.idx_encoder.get_flag_expr::<AB>(0, localv.idx_flags);
        builder
            .when(is_first_idx.clone())
            .assert_eq(local.starting_tidx, AB::Expr::from_usize(2 * DIGEST_SIZE));

        self.starting_tidx_bus.receive(
            builder,
            local.proof_idx,
            StartingTidxMessage {
                air_idx: air_idx.clone() * local.is_valid
                    + AB::Expr::from_usize(self.per_air.len()) * local.is_last,
                tidx: local.starting_tidx.into(),
            },
            or(
                local.is_last,
                and(local.is_valid, not::<AB::Expr>(is_first_idx)),
            ),
        );

        let mut tidx = local.starting_tidx.into();
        self.transcript_bus.receive(
            builder,
            local.proof_idx,
            TranscriptBusMessage {
                tidx: tidx.clone(),
                value: local.is_present.into(),
                is_sample: AB::Expr::ZERO,
            },
            not::<AB::Expr>(is_required.clone()) * local.is_valid,
        );
        tidx += not::<AB::Expr>(is_required) * local.is_valid;

        for (didx, commit_val) in preprocessed_commit.iter().enumerate() {
            self.transcript_bus.receive(
                builder,
                local.proof_idx,
                TranscriptBusMessage {
                    tidx: tidx.clone() + AB::Expr::from_usize(didx),
                    value: commit_val.clone(),
                    is_sample: AB::Expr::ZERO,
                },
                has_preprocessed.clone() * local.is_present,
            );
        }
        tidx += has_preprocessed.clone() * AB::Expr::from_usize(DIGEST_SIZE) * local.is_present;

        self.transcript_bus.receive(
            builder,
            local.proof_idx,
            TranscriptBusMessage {
                tidx: tidx.clone(),
                value: local.log_height.into(),
                is_sample: AB::Expr::ZERO,
            },
            not::<AB::Expr>(has_preprocessed.clone()) * local.is_present,
        );
        tidx += not::<AB::Expr>(has_preprocessed.clone()) * local.is_present;

        (0..self.max_cached).for_each(|i| {
            for didx in 0..DIGEST_SIZE {
                self.transcript_bus.receive(
                    builder,
                    local.proof_idx,
                    TranscriptBusMessage {
                        tidx: tidx.clone(),
                        value: localv.cached_commits[i][didx].into(),
                        is_sample: AB::Expr::ZERO,
                    },
                    cached_present[i].clone() * local.is_present,
                );
                tidx += cached_present[i].clone() * local.is_present;
            }
        });

        let num_pvs_tidx = tidx.clone();
        tidx += num_pvs.clone() * local.is_present;

        self.starting_tidx_bus.send(
            builder,
            local.proof_idx,
            StartingTidxMessage {
                air_idx: air_idx.clone() + AB::F::ONE,
                tidx: tidx.clone(),
            },
            local.is_valid,
        );

        for didx in 0..DIGEST_SIZE {
            self.transcript_bus.receive(
                builder,
                local.proof_idx,
                TranscriptBusMessage {
                    tidx: AB::Expr::from_usize(didx),
                    value: localv.cached_commits[self.max_cached - 1][didx].into(),
                    is_sample: AB::Expr::ZERO,
                },
                local.is_last,
            );

            self.transcript_bus.receive(
                builder,
                local.proof_idx,
                TranscriptBusMessage {
                    tidx: AB::Expr::from_usize(didx + DIGEST_SIZE),
                    value: localv.cached_commits[self.max_cached - 1][didx].into(),
                    is_sample: AB::Expr::ZERO,
                },
                is_min_cached.clone() * local.is_valid,
            );
        }

        ///////////////////////////////////////////////////////////////////////////////////////////
        // AIR SHAPE LOOKUP
        ///////////////////////////////////////////////////////////////////////////////////////////
        self.air_shape_bus.add_key_with_lookups(
            builder,
            local.proof_idx,
            AirShapeBusMessage {
                sort_idx: local.sorted_idx.into(),
                property_idx: AirShapeProperty::AirId.to_field(),
                value: air_idx.clone(),
            },
            local.is_present * (local.num_air_id_lookups + AB::Expr::TWO),
        );

        self.air_presence_bus.add_key_with_lookups(
            builder,
            local.proof_idx,
            AirPresenceBusMessage {
                air_idx: air_idx.clone(),
                is_present: local.is_present.into(),
            },
            local.is_valid * local.num_air_id_lookups,
        );

        self.air_shape_bus.add_key_with_lookups(
            builder,
            local.proof_idx,
            AirShapeBusMessage {
                sort_idx: local.sorted_idx.into(),
                property_idx: AirShapeProperty::NumInteractions.to_field(),
                value: num_interactions.clone(),
            },
            local.is_present,
        );

        let total_width = main_common_width.clone()
            + preprocessed_stacked_width.clone()
            + cached_widths.iter().cloned().sum::<AB::Expr>();

        self.air_shape_bus.add_key_with_lookups(
            builder,
            local.proof_idx,
            AirShapeBusMessage {
                sort_idx: local.sorted_idx.into(),
                property_idx: AirShapeProperty::NeedRot.to_field(),
                value: need_rot.clone(),
            },
            local.is_present * total_width,
        );

        ///////////////////////////////////////////////////////////////////////////////////////////
        // HYPERDIM (SIGNED N) LOOKUP
        ///////////////////////////////////////////////////////////////////////////////////////////
        let l_skip = AB::F::from_usize(self.l_skip);
        let n = local.log_height.into() - l_skip;
        builder.when(local.is_valid).assert_bool(local.n_sign_bit);
        let n_abs = select(local.n_sign_bit, -n.clone(), n.clone());
        // We range check `n_abs` is in `[0, 32)`.
        // We constrain `n = n_sign_bit ? -n_abs : n_abs` and `n := log_height - l_skip`.
        // This implies `log_height - l_skip` is in `(-32, 32)` and `n_abs` is its absolute value.
        // We further use PowerCheckerBus below to range check that `log_height` is in `[0, 32)`.
        self.range_bus.lookup_key(
            builder,
            RangeCheckerBusMessage {
                value: n_abs.clone(),
                max_bits: AB::Expr::from_usize(5),
            },
            local.is_present,
        );

        self.hyperdim_bus.add_key_with_lookups(
            builder,
            local.proof_idx,
            HyperdimBusMessage {
                sort_idx: local.sorted_idx.into(),
                n_abs: n_abs.clone(),
                n_sign_bit: local.n_sign_bit.into(),
            },
            local.is_present * (local.num_air_id_lookups + AB::F::ONE),
        );

        ///////////////////////////////////////////////////////////////////////////////////////////
        // LIFTED HEIGHTS LOOKUP + STACKING COMMITMENTS
        ///////////////////////////////////////////////////////////////////////////////////////////
        // Note that log_lifted_height = max(log_height, l_skip) is constrained to be
        // at most n_stack + l_skip in the stacking module by EqBitsAir.
        let lifted_height = select(
            and(local.n_sign_bit, local.is_present),
            AB::F::from_usize(1 << self.l_skip),
            local.height,
        );
        let log_lifted_height = not(local.n_sign_bit) * n_abs.clone() + l_skip;

        self.pow_bus.lookup_key(
            builder,
            PowerCheckerBusMessage {
                log: local.log_height.into(),
                exp: local.height.into(),
            },
            local.is_present,
        );

        self.lifted_heights_bus.add_key_with_lookups(
            builder,
            local.proof_idx,
            LiftedHeightsBusMessage {
                sort_idx: local.sorted_idx.into(),
                part_idx: AB::Expr::ZERO,
                commit_idx: AB::Expr::ZERO,
                hypercube_dim: n.clone(),
                lifted_height: lifted_height.clone(),
                log_lifted_height: log_lifted_height.clone(),
            },
            local.is_present * main_common_width,
        );

        builder
            .when(and(local.is_first, local.is_valid))
            .assert_one(local.starting_cidx);
        let mut cidx_offset = AB::Expr::ZERO;

        self.lifted_heights_bus.add_key_with_lookups(
            builder,
            local.proof_idx,
            LiftedHeightsBusMessage {
                sort_idx: local.sorted_idx.into(),
                part_idx: cidx_offset.clone() + AB::F::ONE,
                commit_idx: cidx_offset.clone() + local.starting_cidx,
                hypercube_dim: n.clone(),
                lifted_height: lifted_height.clone(),
                log_lifted_height: log_lifted_height.clone(),
            },
            local.is_present * preprocessed_stacked_width,
        );

        self.commitments_bus.add_key_with_lookups(
            builder,
            local.proof_idx,
            CommitmentsBusMessage {
                major_idx: AB::Expr::ZERO,
                minor_idx: cidx_offset.clone() + local.starting_cidx,
                commitment: preprocessed_commit,
            },
            has_preprocessed.clone() * local.is_present * AB::Expr::from_usize(self.commit_mult),
        );
        cidx_offset += has_preprocessed.clone();

        (0..self.max_cached).for_each(|cached_idx| {
            self.lifted_heights_bus.add_key_with_lookups(
                builder,
                local.proof_idx,
                LiftedHeightsBusMessage {
                    sort_idx: local.sorted_idx.into(),
                    part_idx: cidx_offset.clone() + AB::F::ONE,
                    commit_idx: cidx_offset.clone() + local.starting_cidx,
                    hypercube_dim: n.clone(),
                    lifted_height: lifted_height.clone(),
                    log_lifted_height: log_lifted_height.clone(),
                },
                local.is_present * cached_widths[cached_idx].clone(),
            );

            self.commitments_bus.add_key_with_lookups(
                builder,
                local.proof_idx,
                CommitmentsBusMessage {
                    major_idx: AB::Expr::ZERO,
                    minor_idx: cidx_offset.clone() + local.starting_cidx,
                    commitment: localv.cached_commits[cached_idx].map(Into::into),
                },
                cached_present[cached_idx].clone()
                    * local.is_present
                    * AB::Expr::from_usize(self.commit_mult),
            );
            cidx_offset += cached_present[cached_idx].clone();

            let cached_idx_expr = AB::Expr::from_usize(cached_idx);
            self.cached_commit_bus.send(
                builder,
                local.proof_idx,
                CachedCommitBusMessage {
                    air_idx: air_idx.clone(),
                    cached_idx: cached_idx_expr.clone(),
                    global_cached_idx: global_cached_start_idx.clone() + cached_idx_expr,
                    cached_commit: localv.cached_commits[cached_idx].map(Into::into),
                },
                cached_present[cached_idx].clone()
                    * local.is_present
                    * AB::Expr::from_bool(self.continuations_enabled),
            );
        });

        // Only present AIRs have preprocessed or cached commitments, so `starting_cidx` advances
        // by `cidx_offset` after a present AIR and stays the same after an absent one. Since
        // `is_present` implies `is_valid`, these two constraints cover every valid transition.
        builder
            .when(and(local.is_present, not(next.is_last)))
            .assert_eq(local.starting_cidx + cidx_offset, next.starting_cidx);
        builder
            .when(and::<AB::Expr>(is_valid_transition, not(local.is_present)))
            .assert_eq(local.starting_cidx, next.starting_cidx);

        self.commitments_bus.add_key_with_lookups(
            builder,
            local.proof_idx,
            CommitmentsBusMessage {
                major_idx: AB::Expr::ZERO,
                minor_idx: AB::Expr::ZERO,
                commitment: localv.cached_commits[self.max_cached - 1].map(Into::into),
            },
            is_min_cached.clone() * local.is_valid * AB::Expr::from_usize(self.commit_mult),
        );

        if self.continuations_enabled {
            self.pre_hash_bus.send(
                builder,
                local.proof_idx,
                PreHashMessage {
                    vk_pre_hash: localv.cached_commits[self.max_cached - 1],
                },
                local.is_last,
            );
        }

        ///////////////////////////////////////////////////////////////////////////////////////////
        // NUM PUBLIC VALUES
        ///////////////////////////////////////////////////////////////////////////////////////////
        self.num_pvs_bus.send(
            builder,
            local.proof_idx,
            NumPublicValuesMessage {
                air_idx: air_idx.clone(),
                tidx: num_pvs_tidx,
                num_pvs,
            },
            local.is_present * has_pvs,
        );

        ///////////////////////////////////////////////////////////////////////////////////////////
        // INTERACTIONS + GKR MESSAGE
        ///////////////////////////////////////////////////////////////////////////////////////////
        // Constrain that height decomposition is correct. Note we constrained the width
        // decomposition to be correct above.
        builder.when(local.is_valid).assert_eq(
            fold(
                local.lifted_height_limbs.iter().enumerate(),
                AB::Expr::ZERO,
                |acc, (i, limb)| acc + (AB::Expr::from_u32(1 << (i * LIMB_BITS)) * *limb),
            ),
            lifted_height,
        );

        for i in 0..NUM_LIMBS {
            self.range_bus.lookup_key(
                builder,
                RangeCheckerBusMessage {
                    value: local.lifted_height_limbs[i].into(),
                    max_bits: AB::Expr::from_usize(LIMB_BITS),
                },
                local.is_valid,
            );
        }

        // Constrain that num_interactions = height * num_interactions_per_row
        let mut carry = vec![AB::Expr::ZERO; NUM_LIMBS * 2];
        let carry_divide = AB::F::from_u32(1 << LIMB_BITS).inverse();

        for (i, &height_limb) in local.lifted_height_limbs.iter().enumerate() {
            for (j, interactions_limb) in num_interactions_per_row.iter().enumerate() {
                carry[i + j] += height_limb * interactions_limb.clone();
            }
        }

        for i in 0..2 * NUM_LIMBS {
            if i != 0 {
                let prev = carry[i - 1].clone();
                carry[i] += prev;
            }
            carry[i] = AB::Expr::from(carry_divide)
                * (carry[i].clone()
                    - if i < NUM_LIMBS {
                        local.num_interactions_limbs[i].into()
                    } else {
                        AB::Expr::ZERO
                    });
            if i < NUM_LIMBS - 1 {
                self.range_bus.lookup_key(
                    builder,
                    RangeCheckerBusMessage {
                        value: carry[i].clone(),
                        max_bits: AB::Expr::from_usize(LIMB_BITS),
                    },
                    local.is_valid,
                );
            } else {
                builder.when(local.is_valid).assert_zero(carry[i].clone());
            }
        }

        // Constrain total number of interactions is added correctly. For induction, we must also
        // constrain that the initial total number of interactions is zero.
        local.total_interactions_limbs.iter().for_each(|x| {
            builder.when(local.is_first).assert_zero(*x);
        });

        for i in 0..NUM_LIMBS {
            carry[i] = AB::Expr::from(carry_divide)
                * (local.num_interactions_limbs[i].into() + local.total_interactions_limbs[i]
                    - next.total_interactions_limbs[i]
                    + if i > 0 {
                        carry[i - 1].clone()
                    } else {
                        AB::Expr::ZERO
                    });
            if i < NUM_LIMBS - 1 {
                builder.when(local.is_valid).assert_bool(carry[i].clone());
            } else {
                builder.when(local.is_valid).assert_zero(carry[i].clone());
            }
            self.range_bus.lookup_key(
                builder,
                RangeCheckerBusMessage {
                    value: next.total_interactions_limbs[i].into(),
                    max_bits: AB::Expr::from_usize(LIMB_BITS),
                },
                local.is_valid,
            );
        }

        // While the (N + 1)-th row (index N) is invalid, we use it to store the final number
        // of total cells. We thus can always constrain local.total_cells + local.num_cells =
        // next.total_cells when local is valid, and when we're on the summary row we can send
        // the stacking main width message.
        //
        // Note that we must constrain that the is_last flag is set correctly, i.e. it must
        // only be set on the row immediately after the N-th.
        builder.assert_bool(local.is_last);
        builder.when(local.is_last).assert_zero(local.is_valid);
        builder.when(next.is_last).assert_one(local.is_valid);
        builder
            .when(local.sorted_idx - AB::F::from_usize(self.per_air.len() - 1))
            .assert_zero(next.is_last);

        builder.when(local.is_last).assert_one(or(
            next.is_first,
            not::<AB::Expr>(next.is_valid + next.is_last),
        ));

        // Constrain that n_logup is correct, i.e. that there are CELLS_LIMBS * LIMB_BITS - n_logup
        // leading zeroes in total_interactions_limbs. Because we only do this on the is_last row,
        // we can reuse several of our columns to save space.
        //
        // We mark the most significant non-zero limb of local.total_interactions_limbs using the
        // non_zero_marker column array defined below, and the remaining number of leading 0 bits
        // needed within the limb using msb_limb_zero_bits_exp. Column limb_to_range_check is used
        // to store the value of the most significant limb to range check.
        //
        // We constrain limb_to_range_check to be non-zero by asserting it has an inverse when the
        // total number of interactions is non-zero. When the total number of interactions is zero,
        // n_logup must also be 0.
        let non_zero_marker = local.lifted_height_limbs;
        let limb_to_range_check = local.height;
        let limb_to_range_check_inv = local.n_sign_bit;
        let limb_times_inv = limb_to_range_check * limb_to_range_check_inv;
        let msb_limb_zero_bits_exp = local.log_height;
        let n_logup = local.n_logup;

        let mut prefix = AB::Expr::ZERO;
        let mut expected_limb_to_range_check = AB::Expr::ZERO;
        let mut msb_limb_zero_bits = AB::Expr::ZERO;

        for i in (0..NUM_LIMBS).rev() {
            prefix += non_zero_marker[i].into();
            expected_limb_to_range_check += local.total_interactions_limbs[i] * non_zero_marker[i];
            msb_limb_zero_bits += non_zero_marker[i] * AB::F::from_usize((i + 1) * LIMB_BITS);

            builder.when(local.is_last).assert_bool(non_zero_marker[i]);

            let mut when_non_zero_limb =
                builder.when(local.total_interactions_limbs[i] * local.is_last);
            when_non_zero_limb.assert_one(prefix.clone());
            when_non_zero_limb.assert_one(limb_times_inv.clone());
        }

        let mut when_last = builder.when(local.is_last);

        when_last.assert_bool(prefix.clone());
        when_last
            .when(not::<AB::Expr>(limb_times_inv.clone()))
            .assert_zero(n_logup);
        when_last.assert_eq(limb_to_range_check, expected_limb_to_range_check);
        msb_limb_zero_bits -= n_logup + prefix * AB::F::from_usize(self.l_skip);

        self.pow_bus.lookup_key(
            builder,
            PowerCheckerBusMessage {
                log: msb_limb_zero_bits,
                exp: msb_limb_zero_bits_exp.into(),
            },
            local.is_last,
        );

        // When limb_to_range_check is non-zero we range check x and x - 128 to be in [0, 256).
        // This ensures x in [128, 256), which implies that n_logup is exact.
        let shifted_msb_limb = limb_to_range_check * msb_limb_zero_bits_exp;
        self.range_bus.lookup_key(
            builder,
            RangeCheckerBusMessage {
                value: shifted_msb_limb.clone(),
                max_bits: AB::Expr::from_usize(LIMB_BITS),
            },
            local.is_last,
        );

        self.range_bus.lookup_key(
            builder,
            RangeCheckerBusMessage {
                value: shifted_msb_limb - AB::Expr::from_usize(1 << (LIMB_BITS - 1)),
                max_bits: AB::Expr::from_usize(LIMB_BITS),
            },
            local.is_last * limb_times_inv,
        );

        // Constrain n_max on each row. Also constrain that local.is_n_max_greater is one when
        // n_max is greater than n_logup, and zero otherwise.
        builder
            .when(local.is_first)
            .assert_eq(local.n_max, not(local.n_sign_bit) * n_abs);
        builder
            .when(local.is_first)
            .when(local.n_sign_bit)
            .assert_zero(local.n_max);
        builder
            .when(local.is_valid)
            .assert_eq(local.n_max, next.n_max);

        builder.assert_bool(local.is_n_max_greater);
        self.range_bus.lookup_key(
            builder,
            RangeCheckerBusMessage {
                value: (local.n_max - n_logup) * (local.is_n_max_greater * AB::F::TWO - AB::F::ONE),
                max_bits: AB::Expr::from_usize(5),
            },
            local.is_last,
        );

        self.gkr_module_bus.send(
            builder,
            local.proof_idx,
            GkrModuleMessage {
                tidx: local.starting_tidx.into(),
                n_logup: n_logup.into(),
                n_max: local.n_max.into(),
                is_n_max_greater: local.is_n_max_greater.into(),
            },
            local.is_last,
        );

        self.eq_n_logup_n_max_bus.add_key_with_lookups(
            builder,
            local.proof_idx,
            EqNsNLogupMaxMessage {
                n_logup,
                n_max: local.n_max,
            },
            local.is_last,
        );

        // Send n_max value to expression claim air
        self.expression_claim_n_max_bus.send(
            builder,
            local.proof_idx,
            ExpressionClaimNMaxMessage {
                n_max: local.n_max.into(),
            },
            local.is_last,
        );

        // Send n_lift to constraint folding air
        let n_lift = (local.log_height - AB::Expr::from_usize(self.l_skip))
            * (AB::Expr::ONE - local.n_sign_bit);
        self.n_lift_bus.send(
            builder,
            local.proof_idx,
            NLiftMessage {
                air_idx,
                n_lift: n_lift.clone(),
            },
            local.is_present,
        );
        self.eq_3b_shape_bus.add_key_with_lookups(
            builder,
            local.proof_idx,
            Eq3bShapeMessage {
                sort_idx: local.sorted_idx.into(),
                n_lift,
                n_logup: local.n_logup.into(),
                num_interactions,
            },
            local.is_present,
        );

        // Send count of present airs to fraction folder air
        self.fraction_folder_input_bus.send(
            builder,
            local.proof_idx,
            FractionFolderInputMessage {
                num_present_airs: local.num_present,
            },
            local.is_last,
        );

        // Summary-row trace-height bound:
        //   total_interactions < max_interaction_count
        // where `total_interactions` is already accumulated in `total_interactions_limbs`.
        //
        // `max_interaction_count` is decomposed into limbs. Trace generation sets `diff_marker`
        // to the most-significant differing limb (one-hot). We range-check:
        //   selected_delta - 1
        // where
        //   selected_delta =
        //     sum_i(diff_marker[i] * (max_interactions[i] - total_interactions_limbs[i])).
        // This forces `selected_delta` into [1, 2^LIMB_BITS), proving strict inequality.
        let diff_marker = local.num_interactions_limbs;

        let max_interactions =
            decompose_f::<AB::Expr, NUM_LIMBS, LIMB_BITS>(self.max_interaction_count as usize);
        let mut prefix = AB::Expr::ZERO;
        let mut diff_val = AB::Expr::ZERO;

        for i in (0..NUM_LIMBS).rev() {
            let diff_i = max_interactions[i].clone() - local.total_interactions_limbs[i];
            prefix += diff_marker[i];
            diff_val += diff_marker[i] * diff_i.clone();

            builder.when(local.is_last).assert_bool(diff_marker[i]);
            builder
                .when(diff_i * local.is_last)
                .assert_one(prefix.clone());
        }

        builder.when(local.is_last).assert_one(prefix.clone());
        self.range_bus.lookup_key(
            builder,
            RangeCheckerBusMessage {
                value: diff_val - AB::Expr::ONE,
                max_bits: AB::Expr::from_usize(LIMB_BITS),
            },
            local.is_last,
        );
    }
}

pub(super) fn decompose_f<
    F: PrimeCharacteristicRing,
    const LIMBS: usize,
    const LIMB_BITS: usize,
>(
    value: usize,
) -> [F; LIMBS] {
    from_fn(|i| F::from_usize((value >> (i * LIMB_BITS)) & ((1 << LIMB_BITS) - 1)))
}

pub(super) fn decompose_usize<const LIMBS: usize, const LIMB_BITS: usize>(
    value: usize,
) -> [usize; LIMBS] {
    from_fn(|i| (value >> (i * LIMB_BITS)) & ((1 << LIMB_BITS) - 1))
}

pub(super) fn borrow_var_cols<F>(
    slice: &[F],
    idx_flags: usize,
    max_cached: usize,
) -> ProofShapeVarCols<'_, F> {
    let flags_idx = 0;
    let cached_commits_idx = flags_idx + idx_flags;

    let cached_commits = &slice[cached_commits_idx..cached_commits_idx + max_cached * DIGEST_SIZE];
    let cached_commits: &[[F; DIGEST_SIZE]] = unsafe {
        std::slice::from_raw_parts(
            cached_commits.as_ptr() as *const [F; DIGEST_SIZE],
            max_cached,
        )
    };

    ProofShapeVarCols {
        idx_flags: &slice[flags_idx..cached_commits_idx],
        cached_commits,
    }
}

pub(super) fn borrow_var_cols_mut<F>(
    slice: &mut [F],
    idx_flags: usize,
    max_cached: usize,
) -> ProofShapeVarColsMut<'_, F> {
    let flags_idx = 0;
    let cached_commits_idx = flags_idx + idx_flags;

    let cached_commits =
        &mut slice[cached_commits_idx..cached_commits_idx + max_cached * DIGEST_SIZE];
    let cached_commits: &mut [[F; DIGEST_SIZE]] = unsafe {
        std::slice::from_raw_parts_mut(cached_commits.as_ptr() as *mut [F; DIGEST_SIZE], max_cached)
    };

    ProofShapeVarColsMut {
        idx_flags: &mut slice[flags_idx..cached_commits_idx],
        cached_commits,
    }
}
