use std::sync::Arc;

use openvm_circuit::{
    arch::{
        testing::{
            memory::gen_pointer, TestBuilder, TestChipHarness, VmChipTestBuilder,
            BITWISE_OP_LOOKUP_BUS,
        },
        ExecutionBridge,
    },
    system::memory::{offline_checker::MemoryBridge, SharedMemoryHelper},
    utils::get_random_message,
};
use openvm_circuit_primitives::bitwise_op_lookup::{
    BitwiseOperationLookupAir, BitwiseOperationLookupBus, BitwiseOperationLookupChip,
    SharedBitwiseOperationLookupChip,
};
use openvm_instructions::{instruction::Instruction, riscv::RV32_CELL_BITS, LocalOpcode};
use openvm_keccak256_transpiler::XorinOpcode;
use openvm_stark_backend::p3_field::PrimeCharacteristicRing;
use openvm_stark_sdk::{p3_baby_bear::BabyBear, utils::create_seeded_rng};
use rand::rngs::StdRng;
#[cfg(feature = "cuda")]
use rand::Rng;

use crate::{
    constants::KECCAK_RATE_BYTES,
    xorin::{air::XorinVmAir, XorinVmChip, XorinVmExecutor, XorinVmFiller},
};

type F = BabyBear;
type Harness = TestChipHarness<F, XorinVmExecutor, XorinVmAir, XorinVmChip<F>>;
const MAX_TRACE_ROWS: usize = 4096;

fn create_harness_fields(
    execution_bridge: ExecutionBridge,
    memory_bridge: MemoryBridge,
    bitwise_chip: Arc<BitwiseOperationLookupChip<RV32_CELL_BITS>>,
    memory_helper: SharedMemoryHelper<F>,
    address_bits: usize,
) -> (XorinVmAir, XorinVmExecutor, XorinVmChip<F>) {
    let air = XorinVmAir::new(
        execution_bridge,
        memory_bridge,
        bitwise_chip.bus(),
        address_bits,
        XorinOpcode::CLASS_OFFSET,
    );

    let executor = XorinVmExecutor::new(XorinOpcode::CLASS_OFFSET, address_bits);
    let chip = XorinVmChip::new(
        XorinVmFiller::new(bitwise_chip, address_bits),
        memory_helper,
    );
    (air, executor, chip)
}

fn create_test_harness(
    tester: &mut VmChipTestBuilder<F>,
) -> (
    Harness,
    (
        BitwiseOperationLookupAir<RV32_CELL_BITS>,
        SharedBitwiseOperationLookupChip<RV32_CELL_BITS>,
    ),
) {
    let bitwise_bus = BitwiseOperationLookupBus::new(BITWISE_OP_LOOKUP_BUS);
    let bitwise_chip = Arc::new(BitwiseOperationLookupChip::<RV32_CELL_BITS>::new(
        bitwise_bus,
    ));

    let (air, executor, chip) = create_harness_fields(
        tester.execution_bridge(),
        tester.memory_bridge(),
        bitwise_chip.clone(),
        tester.memory_helper(),
        tester.address_bits(),
    );

    let harness = Harness::with_capacity(executor, air, chip, MAX_TRACE_ROWS);

    (harness, (bitwise_chip.air, bitwise_chip))
}

fn set_and_execute(
    tester: &mut VmChipTestBuilder<F>,
    harness: &mut Harness,
    rng: &mut StdRng,
    input_ptr: usize,
    len: usize,
) {
    let buffer_ptr = gen_pointer(rng, len);
    let buffer = get_random_message(rng, len);
    let input = get_random_message(rng, len);
    for i in (0..len).step_by(4) {
        let buffer_word: [F; 4] = std::array::from_fn(|j| F::from_u8(buffer[i + j]));
        let input_word: [F; 4] = std::array::from_fn(|j| F::from_u8(input[i + j]));
        tester.write(2, buffer_ptr + i, buffer_word);
        tester.write(2, input_ptr + i, input_word);
    }

    let rd = gen_pointer(rng, 4);
    let rs1 = gen_pointer(rng, 4);
    let rs2 = gen_pointer(rng, 4);
    tester.write(1, rd, (buffer_ptr as u32).to_le_bytes().map(F::from_u8));
    tester.write(1, rs1, (input_ptr as u32).to_le_bytes().map(F::from_u8));
    tester.write(1, rs2, (len as u32).to_le_bytes().map(F::from_u8));
    tester.execute(
        &mut harness.executor,
        &mut harness.arena,
        &Instruction::from_usize(XorinOpcode::XORIN.global_opcode(), [rd, rs1, rs2, 1, 2]),
    );

    for i in (0..len).step_by(4) {
        let output: [F; 4] = tester.read(2, buffer_ptr + i);
        let expected: [F; 4] = std::array::from_fn(|j| F::from_u8(buffer[i + j] ^ input[i + j]));
        assert_eq!(output, expected);
    }
}

#[test]
fn xorin_chip_positive_tests() {
    let mut rng = create_seeded_rng();
    let mut tester = VmChipTestBuilder::default();
    let (mut harness, bitwise) = create_test_harness(&mut tester);

    for len in (4..=KECCAK_RATE_BYTES).step_by(4) {
        let input_ptr = gen_pointer(&mut rng, len);
        set_and_execute(&mut tester, &mut harness, &mut rng, input_ptr, len);
    }

    // The last input byte may be the last addressable byte.
    let input_ptr = (1 << tester.address_bits()) - KECCAK_RATE_BYTES;
    set_and_execute(
        &mut tester,
        &mut harness,
        &mut rng,
        input_ptr,
        KECCAK_RATE_BYTES,
    );

    tester
        .build()
        .load(harness)
        .load_periphery(bitwise)
        .finalize()
        .simple_test()
        .expect("Verification failed");
}

// todo: complete the negative test (currently wip)
/*
#[allow(clippy::too_many_arguments)]
fn run_xorin_chip_negative_tests(
    prank_sponge: Option<XorinSpongeCols<F>>,
    prank_instruction: Option<XorinInstructionCols<F>>,
    prank_mem_oc: Option<XorinMemoryCols<F>>,
    interaction_error: bool,
) {
    let mut rng = create_seeded_rng();
    let mut tester = VmChipTestBuilder::default();
    let (mut harness, bitwise) = create_test_harness(&mut tester);

    let len = rng.random_range(1..=34) * 4;
    let input_ptr = gen_pointer(&mut rng, len);
    set_and_execute(&mut tester, &mut harness, &mut rng, input_ptr, len);

    use openvm_stark_backend::p3_matrix::dense::DenseMatrix;
    let modify_trace = |trace: &mut DenseMatrix<F>| {
        use std::borrow::BorrowMut;

        use openvm_stark_backend::p3_matrix::Matrix;

        use crate::xorin::columns::XorinVmCols;

        let mut values = trace.row_slice(0).to_vec();
        let width = XorinVmCols::<F>::width();
        // split_at_mut() to avoid the compiler saying that it is
        // unable to determine the size during compile time
        let cols: &mut XorinVmCols<F> = values.split_at_mut(width).0.borrow_mut();

        if let Some(prank_sponge) = prank_sponge {
            cols.sponge = prank_sponge;
        }
        if let Some(prank_instruction) = prank_instruction {
            cols.instruction = prank_instruction;
        }
        if let Some(prank_mem_oc) = prank_mem_oc.clone() {
            cols.mem_oc = prank_mem_oc;
        }
        *trace = RowMajorMatrix::new(values, trace.width());
    };

    use openvm_stark_backend::utils::disable_debug_builder;

    disable_debug_builder();

    let tester = tester
        .build()
        .load_and_prank_trace(harness, modify_trace)
        .load_periphery(bitwise)
        .finalize();

    if interaction_error {
        tester.simple_test_with_expected_error(VerificationError::ChallengePhaseError);
    } else {
        tester.simple_test_with_expected_error(VerificationError::OodEvaluationMismatch);
    }
}
*/

// ////////////////////////////////////////////////////////////////////////////////////
// CUDA TESTS
// ////////////////////////////////////////////////////////////////////////////////////
#[cfg(feature = "cuda")]
use openvm_circuit::arch::{
    testing::{default_bitwise_lookup_bus, GpuChipTestBuilder, GpuTestChipHarness},
    DenseRecordArena,
};

#[cfg(feature = "cuda")]
use crate::{cuda::XorinVmChipGpu, xorin::trace::XorinVmRecordMut};

#[cfg(feature = "cuda")]
type GpuHarness =
    GpuTestChipHarness<F, XorinVmExecutor, XorinVmAir, XorinVmChipGpu, XorinVmChip<F>>;

#[cfg(feature = "cuda")]
fn create_cuda_harness(tester: &GpuChipTestBuilder) -> GpuHarness {
    let bitwise_bus = default_bitwise_lookup_bus();
    let dummy_bitwise_chip = Arc::new(BitwiseOperationLookupChip::<RV32_CELL_BITS>::new(
        bitwise_bus,
    ));

    let (air, executor, cpu_chip) = create_harness_fields(
        tester.execution_bridge(),
        tester.memory_bridge(),
        dummy_bitwise_chip,
        tester.dummy_memory_helper(),
        tester.address_bits(),
    );

    let gpu_chip = XorinVmChipGpu::new(
        tester.range_checker(),
        tester.bitwise_op_lookup(),
        tester.address_bits(),
        tester.timestamp_max_bits() as u32,
    );

    GpuTestChipHarness::with_capacity(executor, air, gpu_chip, cpu_chip, MAX_TRACE_ROWS)
}

#[cfg(feature = "cuda")]
fn cuda_set_and_execute(
    tester: &mut GpuChipTestBuilder,
    executor: &mut XorinVmExecutor,
    arena: &mut DenseRecordArena,
    rng: &mut StdRng,
    len: Option<usize>,
) {
    let len = len.unwrap_or_else(|| rng.random_range(4..=136));
    let len = (len / 4) * 4;
    if len == 0 {
        return;
    }

    let buffer_reg = gen_pointer(rng, 4);
    let input_reg = gen_pointer(rng, 4);
    let len_reg = gen_pointer(rng, 4);

    let buffer_ptr = gen_pointer(rng, len);
    let input_ptr = gen_pointer(rng, len);

    tester.write(
        1,
        buffer_reg,
        (buffer_ptr as u32).to_le_bytes().map(F::from_u8),
    );
    tester.write(
        1,
        input_reg,
        (input_ptr as u32).to_le_bytes().map(F::from_u8),
    );
    tester.write(1, len_reg, (len as u32).to_le_bytes().map(F::from_u8));

    let buffer_data: Vec<u8> = (0..len).map(|_| rng.random()).collect();
    for (i, chunk) in buffer_data.chunks(4).enumerate() {
        let mut word = [F::ZERO; 4];
        for (j, &byte) in chunk.iter().enumerate() {
            word[j] = F::from_u8(byte);
        }
        tester.write(2, buffer_ptr + i * 4, word);
    }

    let input_data: Vec<u8> = (0..len).map(|_| rng.random()).collect();
    for (i, chunk) in input_data.chunks(4).enumerate() {
        let mut word = [F::ZERO; 4];
        for (j, &byte) in chunk.iter().enumerate() {
            word[j] = F::from_u8(byte);
        }
        tester.write(2, input_ptr + i * 4, word);
    }

    let instruction = Instruction::from_usize(
        XorinOpcode::XORIN.global_opcode(),
        [buffer_reg, input_reg, len_reg, 1, 2],
    );

    tester.execute(executor, arena, &instruction);
}

#[cfg(feature = "cuda")]
#[test]
fn test_xorin_cuda_tracegen() {
    let mut rng = create_seeded_rng();
    let mut tester =
        GpuChipTestBuilder::default().with_bitwise_op_lookup(default_bitwise_lookup_bus());

    let mut harness = create_cuda_harness(&tester);

    let num_ops: usize = 5;
    for _ in 0..num_ops {
        cuda_set_and_execute(
            &mut tester,
            &mut harness.executor,
            &mut harness.dense_arena,
            &mut rng,
            None,
        );
    }

    for len in [4, 8, 16, 32, 64, 128, 136] {
        cuda_set_and_execute(
            &mut tester,
            &mut harness.executor,
            &mut harness.dense_arena,
            &mut rng,
            Some(len),
        );
    }

    harness
        .dense_arena
        .get_record_seeker::<XorinVmRecordMut, _>()
        .transfer_to_matrix_arena(&mut harness.matrix_arena);

    tester
        .build()
        .load_gpu_harness(harness)
        .finalize()
        .simple_test()
        .unwrap();
}

#[cfg(feature = "cuda")]
#[test]
fn test_xorin_cuda_tracegen_single() {
    let mut rng = create_seeded_rng();
    let mut tester =
        GpuChipTestBuilder::default().with_bitwise_op_lookup(default_bitwise_lookup_bus());

    let mut harness = create_cuda_harness(&tester);

    cuda_set_and_execute(
        &mut tester,
        &mut harness.executor,
        &mut harness.dense_arena,
        &mut rng,
        Some(16),
    );

    harness
        .dense_arena
        .get_record_seeker::<XorinVmRecordMut, _>()
        .transfer_to_matrix_arena(&mut harness.matrix_arena);

    tester
        .build()
        .load_gpu_harness(harness)
        .finalize()
        .simple_test()
        .unwrap();
}
