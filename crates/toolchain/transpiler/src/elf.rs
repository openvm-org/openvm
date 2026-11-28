// Initial version taken from https://github.com/succinctlabs/sp1/blob/v2.0.0/crates/core/executor/src/disassembler/elf.rs under MIT License
// and https://github.com/risc0/risc0/blob/f61379bf69b24d56e49d6af96a3b284961dcc498/risc0/binfmt/src/elf.rs#L34 under Apache License
use std::{cmp::min, collections::BTreeMap, fmt::Debug};
#[cfg(feature = "function-span")]
use std::{
    collections::{hash_map::Entry, HashMap},
    io::Write,
    path::{Path, PathBuf},
    sync::{LazyLock, Mutex},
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

/// Byte offsets at which the next guest symbol table must be appended, per
/// symbols file, for files already written by this process.
///
/// With the `function-span` feature, `Elf::decode` appends one symbol table per
/// decoded ELF to the file named by `GUEST_SYMBOLS_PATH`, instead of
/// overwriting it on every decode. Decoding several ELFs in one process (e.g.
/// an aggregation guest and the app guest) therefore keeps every ELF's symbols
/// instead of only the last one's (see #3200). The first decode for a path in
/// this process truncates the file, so re-running a benchmark does not
/// accumulate stale tables. Offsets stored in [`FnBound::name`] are absolute
/// offsets into the file, so the existing single-file consumers (e.g.
/// `ci/scripts/metric_unify/flamegraph.py --guest-symbols`) keep working
/// unchanged.
#[cfg(feature = "function-span")]
static GUEST_SYMBOLS_WRITE_OFFSETS: LazyLock<Mutex<HashMap<PathBuf, u64>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Write one ELF's symbol table to the guest symbols file, returning the byte
/// offset at which this table starts in the file.
///
/// The first write for a path in this process truncates the file; later writes
/// append, so every decoded ELF's symbols are retained (see #3200).
#[cfg(feature = "function-span")]
fn write_guest_symbols(guest_symbols_path: &str, buf: &[u8]) -> eyre::Result<u64> {
    let path = Path::new(guest_symbols_path);
    let mut offsets = GUEST_SYMBOLS_WRITE_OFFSETS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    match offsets.get(path) {
        Some(&base) => {
            let mut file = std::fs::OpenOptions::new()
                .append(true)
                .open(path)
                .map_err(|e| {
                    eyre::eyre!(
                        "Failed to open guest symbols file at {guest_symbols_path} for appending: {e}"
                    )
                })?;
            file.write_all(buf)?;
            offsets.insert(path.to_path_buf(), base + buf.len() as u64);
            Ok(base)
        }
        None => {
            let mut file = std::fs::File::create(path).map_err(|e| {
                eyre::eyre!("Failed to create guest symbols file at {guest_symbols_path}: {e}")
            })?;
            file.write_all(buf)?;
            offsets.insert(path.to_path_buf(), buf.len() as u64);
            Ok(0)
        }
    }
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

                let guest_symbols_path = std::env::var("GUEST_SYMBOLS_PATH").map_err(|_| {
                    eyre::eyre!(
                        "GUEST_SYMBOLS_PATH must be set when the `function-span` feature is enabled: \
                         set it to the file path where the guest function symbols should be written \
                         (required for profiling with `perf-metrics`)"
                    )
                })?;
                // Write this ELF's symbol table and learn where it starts in the file,
                // so the `fn_bounds` offsets below are absolute offsets into the file.
                let symbols_base = write_guest_symbols(&guest_symbols_path, buf.as_slice())?;

                for symbol in symtab.iter() {
                    if symbol.st_symtype() == elf::abi::STT_FUNC {
                        fn_bounds.insert(
                            symbol.st_value as u32,
                            FnBound {
                                start: symbol.st_value as u32,
                                end: (symbol.st_value + symbol.st_size - (WORD_SIZE as u64)) as u32,
                                name: (symbols_base as usize + offsets[&symbol.st_name])
                                    .to_string(),
                            },
                        );
                    }
                }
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
                last_exec_end = Some(
                    vaddr
                        .checked_add(mem_size)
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
#[cfg(feature = "function-span")]
mod tests {
    use std::sync::Mutex;

    use openvm_platform::memory::MEM_SIZE;

    use super::*;

    /// Tests in this module mutate the process-wide `GUEST_SYMBOLS_PATH` variable,
    /// so they must not run concurrently with each other. A lock poisoned by a
    /// panicking test is still usable for this purpose.
    static ENV_LOCK: Mutex<()> = Mutex::new(());

    fn env_guard() -> std::sync::MutexGuard<'static, ()> {
        ENV_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn fixture_bytes(guest: &str, file: &str) -> Vec<u8> {
        let path = format!(
            "{}/../../../benchmarks/guest/{}/elf/{}.elf",
            env!("CARGO_MANIFEST_DIR"),
            guest,
            file
        );
        std::fs::read(&path).unwrap_or_else(|e| panic!("failed to read fixture {path}: {e}"))
    }

    fn fib_elf_bytes() -> Vec<u8> {
        fixture_bytes("fibonacci", "openvm-fibonacci-program")
    }

    fn keccak_elf_bytes() -> Vec<u8> {
        fixture_bytes("keccak256", "openvm-keccak256-program")
    }

    fn temp_symbols_path(tag: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "openvm-test-guest-symbols-{}-{}.syms",
            std::process::id(),
            tag
        ))
    }

    /// Resolve every `fn_bounds` name offset against the symbols file, the way
    /// `ci/scripts/metric_unify/flamegraph.py` does, and return the names.
    fn resolve_names(elf: &Elf, symbols: &[u8]) -> Vec<String> {
        elf.fn_bounds
            .values()
            .map(|bound| {
                let offset: usize = bound
                    .name
                    .parse()
                    .unwrap_or_else(|_| panic!("fn_bound name is not an offset: {}", bound.name));
                assert!(
                    offset < symbols.len(),
                    "fn_bound offset {offset} is past the end of the symbols file (len {})",
                    symbols.len()
                );
                let end = symbols[offset..]
                    .iter()
                    .position(|&b| b == 0)
                    .unwrap_or_else(|| panic!("fn_bound offset {offset} has no terminating NUL"));
                String::from_utf8(symbols[offset..offset + end].to_vec()).unwrap()
            })
            .collect()
    }

    #[test]
    fn decode_without_guest_symbols_path_returns_clear_error() {
        let _guard = env_guard();
        let prev = std::env::var("GUEST_SYMBOLS_PATH").ok();
        std::env::remove_var("GUEST_SYMBOLS_PATH");
        let result = Elf::decode(&fib_elf_bytes(), MEM_SIZE.try_into().unwrap());
        match prev {
            Some(value) => std::env::set_var("GUEST_SYMBOLS_PATH", value),
            None => std::env::remove_var("GUEST_SYMBOLS_PATH"),
        }
        let err = result.expect_err("decode should fail without GUEST_SYMBOLS_PATH");
        let msg = err.to_string();
        assert!(
            msg.contains("GUEST_SYMBOLS_PATH"),
            "error should name GUEST_SYMBOLS_PATH, got: {msg}"
        );
        assert!(
            msg.contains("must be set"),
            "error should tell the user to set GUEST_SYMBOLS_PATH, got: {msg}"
        );
    }

    #[test]
    fn decode_retains_symbols_of_multiple_elfs() {
        let _guard = env_guard();
        let path = temp_symbols_path("multi");
        let _ = std::fs::remove_file(&path);
        let prev = std::env::var("GUEST_SYMBOLS_PATH").ok();
        std::env::set_var("GUEST_SYMBOLS_PATH", &path);
        let fib =
            Elf::decode(&fib_elf_bytes(), MEM_SIZE.try_into().unwrap()).expect("fibonacci decode");
        let keccak =
            Elf::decode(&keccak_elf_bytes(), MEM_SIZE.try_into().unwrap()).expect("keccak decode");
        match prev {
            Some(value) => std::env::set_var("GUEST_SYMBOLS_PATH", value),
            None => std::env::remove_var("GUEST_SYMBOLS_PATH"),
        }
        let symbols = std::fs::read(&path).expect("symbols file should exist");
        let _ = std::fs::remove_file(&path);
        let text = String::from_utf8_lossy(&symbols);
        // Both ELFs' function names must be present (before the fix, the second
        // decode overwrites the file and only the last ELF's names survive).
        assert!(
            text.contains("fibonacci"),
            "symbols file should still contain the first ELF's names"
        );
        assert!(
            text.contains("keccak"),
            "symbols file should contain the second ELF's names"
        );
        // And every fn_bounds offset of both ELFs must resolve into the file.
        let fib_names = resolve_names(&fib, &symbols);
        assert!(
            fib_names.iter().any(|n| n.contains("fibonacci")),
            "first ELF's fn_bounds offsets should resolve to its names, got: {fib_names:?}"
        );
        let keccak_names = resolve_names(&keccak, &symbols);
        assert!(
            keccak_names.iter().any(|n| n.contains("keccak")),
            "second ELF's fn_bounds offsets should resolve to its names, got: {keccak_names:?}"
        );
    }
}
