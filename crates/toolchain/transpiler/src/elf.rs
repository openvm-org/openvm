// Initial version taken from https://github.com/succinctlabs/sp1/blob/v2.0.0/crates/core/executor/src/disassembler/elf.rs under MIT License
// and https://github.com/risc0/risc0/blob/f61379bf69b24d56e49d6af96a3b284961dcc498/risc0/binfmt/src/elf.rs#L34 under Apache License
use std::{cmp::min, collections::BTreeMap, fmt::Debug};
#[cfg(feature = "function-span")]
use std::{
    collections::{hash_map::Entry, HashMap},
    io::Write,
};

use elf::{
    abi::{EM_RISCV, ET_EXEC, PF_X, PT_LOAD},
    endian::LittleEndian,
    file::Class,
    ElfBytes,
};
use eyre::{self, bail, ContextCompat};
#[cfg(feature = "function-span")]
use openvm_instructions::exe::FnBound;
use openvm_instructions::{exe::FnBounds, program::MAX_ALLOWED_PC};
use openvm_platform::WORD_SIZE;

/// RISC-V 32IM ELF (Executable and Linkable Format) File.
///
/// This file represents a binary in the ELF format, specifically the RISC-V 32IM architecture
/// with the following extensions:
///
/// - Base Integer Instruction Set (I)
/// - Integer Multiplication and Division (M)
///
/// This format is commonly used in embedded systems and is supported by many compilers.
#[derive(Debug, Clone)]
pub struct Elf {
    /// The instructions of the program encoded as 32-bits.
    pub instructions: Vec<u32>,
    /// The start address of the program.
    pub(crate) pc_start: u32,
    /// The base address of the program.
    pub(crate) pc_base: u32,
    /// The initial memory image, useful for global constants.
    pub(crate) memory_image: BTreeMap<u32, u32>,
    /// Debug info for spanning benchmark metrics by function.
    pub(crate) fn_bounds: FnBounds,
}

impl Elf {
    /// Create a new [Elf].
    pub(crate) const fn new(
        instructions: Vec<u32>,
        pc_start: u32,
        pc_base: u32,
        memory_image: BTreeMap<u32, u32>,
        fn_bounds: FnBounds,
    ) -> Self {
        Self {
            instructions,
            pc_start,
            pc_base,
            memory_image,
            fn_bounds,
        }
    }

    /// Parse the ELF file into a vector of 32-bit encoded instructions and the first memory
    /// address.
    ///
    /// # Errors
    ///
    /// This function may return an error if the ELF is not valid.
    ///
    /// Reference: [Executable and Linkable Format](https://en.wikipedia.org/wiki/Executable_and_Linkable_Format)
    pub fn decode(input: &[u8], max_mem: u32) -> eyre::Result<Self> {
        let mut image: BTreeMap<u32, u32> = BTreeMap::new();

        // Parse the ELF file assuming that it is little-endian..
        let elf = ElfBytes::<LittleEndian>::minimal_parse(input)
            .map_err(|err| eyre::eyre!("Elf parse error: {err}"))?;

        // Some sanity checks to make sure that the ELF file is valid.
        if elf.ehdr.class != Class::ELF32 {
            bail!("Not a 32-bit ELF");
        } else if elf.ehdr.e_machine != EM_RISCV {
            bail!("Invalid machine type, must be RISC-V");
        } else if elf.ehdr.e_type != ET_EXEC {
            bail!("Invalid ELF type, must be executable");
        }

        #[cfg(not(feature = "function-span"))]
        let fn_bounds = Default::default();

        #[cfg(feature = "function-span")]
        let mut fn_bounds = FnBounds::new();
        #[cfg(feature = "function-span")]
        {
            if let Some((symtab, stringtab)) = elf.symbol_table()? {
                let mut fn_names = Vec::new();
                for symbol in symtab.iter() {
                    if symbol.st_symtype() == elf::abi::STT_FUNC {
                        let raw_name = stringtab.get(symbol.st_name as usize).unwrap().to_string();
                        let demangled_name = rustc_demangle::demangle(&raw_name).to_string();
                        fn_names.push((demangled_name, symbol.st_name));
                    }
                }

                let mut buf = Vec::new();
                let mut offsets = HashMap::new();
                buf.push(0);
                for (name, st_name) in fn_names {
                    if let Entry::Vacant(e) = offsets.entry(st_name) {
                        let offset = buf.len();
                        e.insert(offset);
                        buf.extend_from_slice(name.as_bytes());
                        buf.push(0);
                    }
                }

                for symbol in symtab.iter() {
                    if symbol.st_symtype() == elf::abi::STT_FUNC {
                        fn_bounds.insert(
                            symbol.st_value as u32,
                            FnBound {
                                start: symbol.st_value as u32,
                                end: (symbol.st_value + symbol.st_size - (WORD_SIZE as u64)) as u32,
                                name: offsets[&symbol.st_name].to_string(),
                            },
                        );
                    }
                }

                let guest_symbols_path = std::env::var("GUEST_SYMBOLS_PATH")
                    .map_err(|e| eyre::eyre!("{e}: GUEST_SYMBOLS_PATH"))?;
                let mut guest_symbols_file =
                    std::fs::File::create(&guest_symbols_path).map_err(|e| {
                        eyre::eyre!(
                            "Failed to create guest symbols file at {guest_symbols_path}: {e}"
                        )
                    })?;
                guest_symbols_file.write_all(buf.as_slice())?;
            } else {
                println!("No symbol table found");
            }
        }

        // Get the entrypoint of the ELF file as an u32.
        let entry: u32 = elf
            .ehdr
            .e_entry
            .try_into()
            .map_err(|err| eyre::eyre!("e_entry was larger than 32 bits. {err}"))?;

        // Make sure the entrypoint is valid.
        if entry >= max_mem || !entry.is_multiple_of(WORD_SIZE as u32) {
            bail!("Invalid entrypoint");
        }

        // Get the segments of the ELF file.
        let segments = elf
            .segments()
            .ok_or_else(|| eyre::eyre!("Missing segment table"))?;
        if segments.len() > 256 {
            bail!("Too many program headers");
        }

        let mut instructions: Vec<u32> = Vec::new();
        let mut base_address = u32::MAX;
        // Track the end of the last executable segment to detect non-contiguous executable
        // segments.
        let mut last_exec_end: Option<u32> = None;

        // Collect and sort PT_LOAD segments by virtual address to ensure executable
        // segment contiguity checks are correct regardless of ELF header ordering.
        let mut load_segments: Vec<_> = segments.iter().filter(|x| x.p_type == PT_LOAD).collect();
        load_segments.sort_by_key(|s| s.p_vaddr);

        for segment in load_segments {
            // Get the file size of the segment as an u32.
            let file_size: u32 = segment.p_filesz.try_into()?;
            if file_size >= max_mem {
                bail!("invalid segment file_size");
            }

            // Get the memory size of the segment as an u32.
            let mem_size: u32 = segment.p_memsz.try_into()?;
            if mem_size >= max_mem {
                bail!("Invalid segment mem_size");
            }

            // Get the virtual address of the segment as an u32.
            let vaddr: u32 = segment.p_vaddr.try_into()?;
            if !vaddr.is_multiple_of(WORD_SIZE as u32) {
                bail!("vaddr {vaddr:08x} is unaligned");
            }

            // Track executable segments and reject non-contiguous ones.
            if (segment.p_flags & PF_X) != 0 {
                if let Some(prev_end) = last_exec_end {
                    if vaddr != prev_end {
                        bail!(
                            "Non-contiguous executable segments are not supported: \
                             previous segment ended at 0x{prev_end:08x}, \
                             next segment starts at 0x{vaddr:08x}"
                        );
                    }
                }
                if base_address > vaddr {
                    base_address = vaddr;
                }
                // Only the words read from the file are pushed to `instructions` below, so the
                // next executable segment must start right after the last of them. Using
                // `mem_size` here would let a zero-filled tail shift every later instruction.
                let loaded_bytes = min(file_size, mem_size)
                    .div_ceil(WORD_SIZE as u32)
                    .checked_mul(WORD_SIZE as u32);
                last_exec_end = Some(
                    loaded_bytes
                        .and_then(|len| vaddr.checked_add(len))
                        .ok_or_else(|| eyre::eyre!("executable segment end address overflow"))?,
                );
            }

            // Get the offset to the segment.
            let offset: u32 = segment.p_offset.try_into()?;

            // Read the segment and decode each word as an instruction.
            for i in (0..mem_size).step_by(WORD_SIZE) {
                let addr = vaddr
                    .checked_add(i)
                    .ok_or_else(|| eyre::eyre!("vaddr overflow"))?;
                if addr >= max_mem {
                    bail!(
                        "address [0x{addr:08x}] exceeds maximum address for guest programs [0x{max_mem:08x}]"
                    );
                } else if addr > MAX_ALLOWED_PC && (segment.p_flags & PF_X) != 0 {
                    bail!("instruction address [0x{addr:08x}] exceeds maximum PC [0x{MAX_ALLOWED_PC:08x}]");
                }

                // If we are reading past the end of the file, then break.
                if i >= file_size {
                    image.insert(addr, 0);
                    continue;
                }

                // Get the word as an u32 but make sure we don't read pass the end of the file.
                let mut word = 0;
                let len = min(file_size - i, WORD_SIZE as u32);
                for j in 0..len {
                    let offset = (offset + i + j) as usize;
                    let byte = input.get(offset).context("Invalid segment offset")?;
                    word |= u32::from(*byte) << (j * 8);
                }
                image.insert(addr, word);
                if (segment.p_flags & PF_X) != 0 {
                    instructions.push(word);
                }
            }
        }

        Ok(Elf::new(
            instructions,
            entry,
            base_address,
            image,
            fn_bounds,
        ))
    }
}

#[cfg(test)]
mod tests {
    use elf::abi::{PF_R, PF_X};

    use super::*;

    /// Builds a minimal 32-bit RISC-V executable whose `PT_LOAD` segments are given as
    /// `(vaddr, file words, mem_size, flags)`.
    fn build_elf(entry: u32, segments: &[(u32, &[u32], u32, u32)]) -> Vec<u8> {
        const EHDR_SIZE: u32 = 52;
        const PHDR_SIZE: u32 = 32;
        let mut out = Vec::new();
        out.extend_from_slice(&[0x7f, b'E', b'L', b'F', 1, 1, 1]);
        out.resize(16, 0);
        out.extend_from_slice(&ET_EXEC.to_le_bytes());
        out.extend_from_slice(&EM_RISCV.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes()); // e_version
        out.extend_from_slice(&entry.to_le_bytes());
        out.extend_from_slice(&EHDR_SIZE.to_le_bytes()); // e_phoff
        out.extend_from_slice(&0u32.to_le_bytes()); // e_shoff
        out.extend_from_slice(&0u32.to_le_bytes()); // e_flags
        out.extend_from_slice(&(EHDR_SIZE as u16).to_le_bytes());
        out.extend_from_slice(&(PHDR_SIZE as u16).to_le_bytes());
        out.extend_from_slice(&(segments.len() as u16).to_le_bytes());
        out.extend_from_slice(&[0; 6]); // e_shentsize, e_shnum, e_shstrndx

        let mut offset = EHDR_SIZE + PHDR_SIZE * segments.len() as u32;
        for (vaddr, words, mem_size, flags) in segments {
            let file_size = (words.len() * WORD_SIZE) as u32;
            for field in [
                PT_LOAD, offset, *vaddr, *vaddr, file_size, *mem_size, *flags, 4,
            ] {
                out.extend_from_slice(&field.to_le_bytes());
            }
            offset += file_size;
        }
        for (_, words, _, _) in segments {
            for word in *words {
                out.extend_from_slice(&word.to_le_bytes());
            }
        }
        out
    }

    #[test]
    fn executable_segment_after_zero_filled_tail_is_rejected() {
        // The first executable segment has 8 bytes in the file but 16 bytes in memory, so the
        // second one starts at 0x1010. Only the 2 file words of the first segment become
        // instructions, so accepting this layout would place the instruction at 0x1010 at
        // index 2, which `Program` maps to pc 0x1008.
        let input = build_elf(
            0x1000,
            &[
                (0x1000, &[0x11, 0x22], 16, PF_R | PF_X),
                (0x1010, &[0x33, 0x44], 8, PF_R | PF_X),
            ],
        );
        let result = Elf::decode(&input, MAX_ALLOWED_PC + 1);
        assert!(
            result.is_err(),
            "decoded instructions {:x?} with pc_base 0x{:x}",
            result.as_ref().map(|elf| &elf.instructions).unwrap(),
            result.as_ref().map(|elf| elf.pc_base).unwrap()
        );
    }

    #[test]
    fn contiguous_executable_segments_are_accepted() {
        let input = build_elf(
            0x1000,
            &[
                (0x1000, &[0x11, 0x22], 8, PF_R | PF_X),
                (0x1008, &[0x33, 0x44], 8, PF_R | PF_X),
            ],
        );
        let elf = Elf::decode(&input, MAX_ALLOWED_PC + 1).unwrap();
        assert_eq!(elf.pc_base, 0x1000);
        assert_eq!(elf.instructions, vec![0x11, 0x22, 0x33, 0x44]);
    }
}
