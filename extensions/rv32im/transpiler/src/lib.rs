use std::marker::PhantomData;

use openvm_instructions::{
    instruction::Instruction, riscv::RV32_REGISTER_NUM_LIMBS, LocalOpcode, PhantomDiscriminant,
    SystemOpcode,
};
use openvm_rv32im_guest::{
    PhantomImm, CSR_OPCODE, HINT_BUFFER_IMM, HINT_FUNCT3, HINT_STOREW_IMM, PHANTOM_FUNCT3,
    REVEAL_FUNCT3, RV32M_FUNCT7, RV32_ALU_OPCODE, SYSTEM_OPCODE, TERMINATE_FUNCT3,
};
pub use openvm_rv32im_guest::{MAX_HINT_BUFFER_WORDS, MAX_HINT_BUFFER_WORDS_BITS};
use openvm_stark_backend::p3_field::PrimeField32;
use openvm_transpiler::{util::unimp, TranspilerExtension, TranspilerOutput};
use rrs::InstructionTranspiler;
use rrs_lib::{
    instruction_formats::{IType, RType, OPCODE_JALR, OPCODE_OP_IMM},
    process_instruction,
};

mod instructions;
pub mod rrs;
pub use instructions::*;

#[derive(Default)]
pub struct Rv32ITranspilerExtension;

#[derive(Default)]
pub struct Rv32MTranspilerExtension;

#[derive(Default)]
pub struct Rv32IoTranspilerExtension;

impl<F: PrimeField32> TranspilerExtension<F> for Rv32ITranspilerExtension {
    fn process_custom(&self, instruction_stream: &[u32]) -> Option<TranspilerOutput<F>> {
        let mut transpiler = InstructionTranspiler::<F>(PhantomData);
        if instruction_stream.is_empty() {
            return None;
        }
        let instruction_u32 = instruction_stream[0];
        if is_misdecoded_by_rrs(instruction_u32) {
            return None;
        }

        let opcode = (instruction_u32 & 0x7f) as u8;
        let funct3 = ((instruction_u32 >> 12) & 0b111) as u8; // All our instructions are R-, I- or
                                                              // B-type

        let instruction = match (opcode, funct3) {
            (CSR_OPCODE, _) => {
                eprintln!(
                    "Transpiling system / CSR instruction: {instruction_u32:b} (opcode = {opcode:07b}, funct3 = {funct3:03b}) to unimp"
                );
                return Some(TranspilerOutput::one_to_one(unimp()));
            }
            (SYSTEM_OPCODE, TERMINATE_FUNCT3) => {
                let dec_insn = IType::new(instruction_u32);
                Some(Instruction {
                    opcode: SystemOpcode::TERMINATE.global_opcode(),
                    c: F::from_u8(dec_insn.imm.try_into().expect("exit code must be byte")),
                    ..Default::default()
                })
            }
            (SYSTEM_OPCODE, PHANTOM_FUNCT3) => {
                let dec_insn = IType::new(instruction_u32);
                PhantomImm::from_repr(dec_insn.imm as u16).map(|phantom| match phantom {
                    PhantomImm::HintInput => Instruction::phantom(
                        PhantomDiscriminant(Rv32Phantom::HintInput as u16),
                        F::ZERO,
                        F::ZERO,
                        0,
                    ),
                    PhantomImm::HintRandom => Instruction::phantom(
                        PhantomDiscriminant(Rv32Phantom::HintRandom as u16),
                        F::from_usize(RV32_REGISTER_NUM_LIMBS * dec_insn.rd),
                        F::ZERO,
                        0,
                    ),
                    PhantomImm::PrintStr => Instruction::phantom(
                        PhantomDiscriminant(Rv32Phantom::PrintStr as u16),
                        F::from_usize(RV32_REGISTER_NUM_LIMBS * dec_insn.rd),
                        F::from_usize(RV32_REGISTER_NUM_LIMBS * dec_insn.rs1),
                        0,
                    ),
                })
            }
            (RV32_ALU_OPCODE, _) => {
                // Exclude RV32M instructions from this transpiler extension
                let dec_insn = RType::new(instruction_u32);
                let funct7 = dec_insn.funct7 as u8;
                match funct7 {
                    RV32M_FUNCT7 => None,
                    _ => process_instruction(&mut transpiler, instruction_u32),
                }
            }
            _ => process_instruction(&mut transpiler, instruction_u32),
        };

        instruction.map(TranspilerOutput::one_to_one)
    }
}

impl<F: PrimeField32> TranspilerExtension<F> for Rv32MTranspilerExtension {
    fn process_custom(&self, instruction_stream: &[u32]) -> Option<TranspilerOutput<F>> {
        if instruction_stream.is_empty() {
            return None;
        }
        let instruction_u32 = instruction_stream[0];

        let opcode = (instruction_u32 & 0x7f) as u8;
        if opcode != RV32_ALU_OPCODE {
            return None;
        }

        let dec_insn = RType::new(instruction_u32);
        let funct7 = dec_insn.funct7 as u8;
        if funct7 != RV32M_FUNCT7 {
            return None;
        }

        let instruction = process_instruction(
            &mut InstructionTranspiler::<F>(PhantomData),
            instruction_u32,
        );

        instruction.map(TranspilerOutput::one_to_one)
    }
}

impl<F: PrimeField32> TranspilerExtension<F> for Rv32IoTranspilerExtension {
    fn process_custom(&self, instruction_stream: &[u32]) -> Option<TranspilerOutput<F>> {
        if instruction_stream.is_empty() {
            return None;
        }
        let instruction_u32 = instruction_stream[0];

        let opcode = (instruction_u32 & 0x7f) as u8;
        let funct3 = ((instruction_u32 >> 12) & 0b111) as u8; // All our instructions are R-, I- or
                                                              // B-type

        if opcode != SYSTEM_OPCODE {
            return None;
        }

        let instruction = match funct3 {
            HINT_FUNCT3 => {
                let dec_insn = IType::new(instruction_u32);
                let imm_u16 = (dec_insn.imm as u32) & 0xffff;
                match imm_u16 {
                    HINT_STOREW_IMM => Some(Instruction::from_isize(
                        Rv32HintStoreOpcode::HINT_STOREW.global_opcode(),
                        0,
                        (RV32_REGISTER_NUM_LIMBS * dec_insn.rd) as isize,
                        0,
                        1,
                        2,
                    )),
                    HINT_BUFFER_IMM => Some(Instruction::from_isize(
                        Rv32HintStoreOpcode::HINT_BUFFER.global_opcode(),
                        (RV32_REGISTER_NUM_LIMBS * dec_insn.rs1) as isize,
                        (RV32_REGISTER_NUM_LIMBS * dec_insn.rd) as isize,
                        0,
                        1,
                        2,
                    )),
                    _ => None,
                }
            }
            REVEAL_FUNCT3 => {
                let dec_insn = IType::new(instruction_u32);
                let imm_u16 = (dec_insn.imm as u32) & 0xffff;
                // REVEAL_RV32 is a pseudo-instruction for STOREW_RV32 a,b,c,1,3
                Some(Instruction::large_from_isize(
                    Rv32LoadStoreOpcode::STOREW.global_opcode(),
                    (RV32_REGISTER_NUM_LIMBS * dec_insn.rs1) as isize,
                    (RV32_REGISTER_NUM_LIMBS * dec_insn.rd) as isize,
                    imm_u16 as isize,
                    1,
                    3,
                    1,
                    (dec_insn.imm < 0) as isize,
                ))
            }
            _ => return None,
        };

        instruction.map(TranspilerOutput::one_to_one)
    }
}

/// Whether `rrs_lib::process_instruction` would decode `instruction` as a different, valid
/// instruction. It decodes SLLI without checking funct7 and JALR without checking funct3, so
/// reserved and extension encodings in those slots (for example Zbb `clz`, which is SLLI with a
/// nonzero funct7) would otherwise transpile into a shift or jump with different semantics.
fn is_misdecoded_by_rrs(instruction: u32) -> bool {
    let opcode = instruction & 0x7f;
    let funct3 = (instruction >> 12) & 0b111;
    let funct7 = instruction >> 25;
    (opcode == OPCODE_OP_IMM && funct3 == 0b001 && funct7 != 0)
        || (opcode == OPCODE_JALR && funct3 != 0)
}

#[cfg(test)]
mod tests {
    use openvm_stark_backend::p3_field::PrimeCharacteristicRing;
    use p3_baby_bear::BabyBear;

    use super::*;

    #[test]
    fn csr_zero_writes_terminate() {
        for csr in 0u32..4096 {
            let output: TranspilerOutput<BabyBear> = Rv32ITranspilerExtension
                .process_custom(&[(csr << 20) | 0x1073])
                .unwrap();
            let instruction = output.instructions[0].as_ref().unwrap();
            assert_eq!(instruction.opcode, SystemOpcode::TERMINATE.global_opcode());
            assert_eq!(instruction.c, BabyBear::TWO);
        }
    }

    #[test]
    fn rejects_reserved_slli_and_jalr_encodings() {
        let process = |word: u32| -> Option<TranspilerOutput<BabyBear>> {
            Rv32ITranspilerExtension.process_custom(&[word])
        };
        // slli a0, a0, 3 and jalr ra, 0(t0)
        assert!(process(0x0035_1513).is_some());
        assert!(process(0x0002_80e7).is_some());
        // Zbb clz a0, a0 occupies SLLI's slot with funct7 = 0b0110000
        assert!(process(0x6005_1513).is_none());
        // JALR with funct3 = 1 is reserved
        assert!(process(0x0000_9067).is_none());
    }
}
