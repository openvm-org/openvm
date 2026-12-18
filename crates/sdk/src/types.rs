use std::sync::Arc;

use derive_more::derive::From;
use eyre::Result;
use openvm::platform::memory::MEM_SIZE;
use openvm_circuit::{
    arch::instructions::exe::VmExe, system::memory::dimensions::MemoryDimensions,
};
use openvm_continuations::CommitBytes;
use openvm_stark_backend::{
    codec::{Decode, Encode},
    keygen::types::MultiStarkVerifyingKey,
    proof::Proof,
};
use openvm_stark_sdk::config::baby_bear_poseidon2::Digest;
use openvm_transpiler::elf::Elf;
use openvm_verify_stark_host::{
    codec::{decode_deferral_merkle_proofs, decode_user_pvs_proof},
    pvs::VkCommit,
    vk::VerificationBaseline,
    VmStarkProof,
};
use serde::{Deserialize, Serialize};
use serde_with::serde_as;

use crate::{F, OPENVM_VERSION};

#[derive(From)]
pub enum ExecutableFormat {
    Elf(Elf),
    VmExe(VmExe<crate::F>),
    SharedVmExe(Arc<VmExe<crate::F>>),
}

impl<'a> From<&'a [u8]> for ExecutableFormat {
    fn from(bytes: &'a [u8]) -> Self {
        // `From` is infallible, so a decode failure has to panic. Surface the
        // underlying error directly instead of prefixing it with "Invalid ELF
        // bytes", which misattributes errors such as a missing
        // `GUEST_SYMBOLS_PATH` to the ELF itself (see #3200).
        let elf =
            Elf::decode(bytes, MEM_SIZE.try_into().unwrap()).unwrap_or_else(|err| panic!("{err}"));
        ExecutableFormat::Elf(elf)
    }
}
impl From<Vec<u8>> for ExecutableFormat {
    fn from(bytes: Vec<u8>) -> Self {
        ExecutableFormat::from(&bytes[..])
    }
}

/// Number of bytes in a Bn254.
#[allow(dead_code)]
pub(crate) const BN254_BYTES: usize = 32;
/// Number of Bn254 in `accumulator` field (KZG accumulator).
pub const NUM_BN254_ACCUMULATOR: usize = 12;
/// Number of Bn254 in `proof` field for a circuit with only 1 advice column.
#[cfg(feature = "evm-prove")]
#[allow(dead_code)]
pub(crate) const NUM_BN254_PROOF: usize = 43;

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ProofData {
    #[serde(with = "prefixed_hex")]
    /// KZG accumulator.
    pub accumulator: Vec<u8>,
    #[serde(with = "prefixed_hex")]
    /// Bn254 proof in little-endian bytes. The circuit only has 1 advice column, so the proof is
    /// of length `NUM_BN254_PROOF * BN254_BYTES`.
    pub proof: Vec<u8>,
}

mod prefixed_hex {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(bytes: &Vec<u8>, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&format!("0x{}", hex::encode(bytes)))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<u8>, D::Error> {
        let hex_str = String::deserialize(deserializer)?;
        let hex_str = hex_str.strip_prefix("0x").unwrap_or(&hex_str);
        hex::decode(hex_str).map_err(serde::de::Error::custom)
    }
}

// =================== EVM types (evm-prove feature) ===================

#[cfg(feature = "evm-prove")]
pub use openvm_static_verifier::wrapper::EvmVerifierByteCode;

#[cfg(feature = "evm-prove")]
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EvmHalo2Verifier {
    pub halo2_verifier_code: String,
    pub openvm_verifier_code: String,
    pub openvm_verifier_interface: String,
    pub artifact: EvmVerifierByteCode,
}

/// Application execution commitment pair (big-endian 32-byte values).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct AppExecutionCommit {
    pub app_exe_commit: openvm_continuations::CommitBytes,
    pub app_vm_commit: openvm_continuations::CommitBytes,
}

#[cfg(feature = "evm-prove")]
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct EvmProof {
    /// The openvm major and minor version v{}.{}. The proof format will not change on patch
    /// versions.
    pub version: String,
    #[serde(flatten)]
    /// Bn254 public value app commits.
    pub app_commit: AppExecutionCommit,
    #[serde(with = "prefixed_hex")]
    /// User public values packed into bytes.
    pub user_public_values: Vec<u8>,
    /// Byte encoding of the `proof`.
    pub proof_data: ProofData,
}

#[cfg(feature = "evm-prove")]
#[derive(Debug, thiserror::Error)]
pub enum EvmProofConversionError {
    #[error("Invalid length of instances: expected more than {}, got {0}", NUM_BN254_ACCUMULATOR + 2)]
    InvalidLengthInstances(usize),
    #[error("Accumulator length {0} is not a multiple of {BN254_BYTES}")]
    InvalidAccumulatorLength(usize),
    #[error("Value is not a canonical Bn254 scalar")]
    NonCanonicalScalar,
    #[error(transparent)]
    NonCanonicalCommit(#[from] openvm_continuations::CommitBytesError),
}

#[cfg(feature = "evm-prove")]
impl EvmProof {
    #[cfg(feature = "evm-verify")]
    /// Return bytes calldata to be passed to the verifier contract.
    pub fn verifier_calldata(self) -> Vec<u8> {
        use alloy_sol_types::SolCall;

        use crate::solidity::IOpenVmHalo2Verifier;

        let EvmProof {
            user_public_values,
            app_commit,
            proof_data,
            version: _,
        } = self;

        let ProofData { accumulator, proof } = proof_data;

        let mut proof_data_bytes = accumulator;
        proof_data_bytes.extend(proof);

        IOpenVmHalo2Verifier::verifyCall {
            publicValues: user_public_values.into(),
            proofData: proof_data_bytes.into(),
            appExeCommit: (*app_commit.app_exe_commit.as_slice()).into(),
            appVmCommit: (*app_commit.app_vm_commit.as_slice()).into(),
        }
        .abi_encode()
    }

    #[cfg(feature = "evm-verify")]
    pub fn fallback_calldata(&self) -> Result<Vec<u8>, EvmProofConversionError> {
        let raw: openvm_static_verifier::keygen::RawEvmProof = self.clone().try_into()?;
        Ok(encode_raw_evm_proof_calldata(&raw))
    }
}

/// Encode a [`RawEvmProof`](openvm_static_verifier::keygen::RawEvmProof) as calldata for the
/// fallback (raw) verifier.
///
/// Format: each instance as 32-byte big-endian, followed by raw proof bytes.
#[cfg(feature = "evm-verify")]
pub fn encode_raw_evm_proof_calldata(
    proof: &openvm_static_verifier::keygen::RawEvmProof,
) -> Vec<u8> {
    let mut calldata = Vec::new();
    for instance in &proof.instances {
        // Fr::to_bytes() is little-endian; EVM expects big-endian
        let mut bytes = instance.to_bytes();
        bytes.reverse();
        calldata.extend_from_slice(&bytes);
    }
    calldata.extend_from_slice(&proof.proof);
    calldata
}

/// Convert `RawEvmProof` → `EvmProof`.
///
/// Instance layout (with KZG accumulator from wrapper circuit):
/// - `instances[0..12]`: KZG accumulator (12 Fr values)
/// - `instances[12]`: app_exe_commit (Fr)
/// - `instances[13]`: app_vm_commit (Fr)
/// - `instances[14..]`: user public values (each byte as Fr)
#[cfg(feature = "evm-prove")]
impl TryFrom<openvm_static_verifier::keygen::RawEvmProof> for EvmProof {
    type Error = EvmProofConversionError;

    fn try_from(raw: openvm_static_verifier::keygen::RawEvmProof) -> Result<Self, Self::Error> {
        use openvm_continuations::CommitBytes;

        let openvm_static_verifier::keygen::RawEvmProof { instances, proof } = raw;
        if instances.len() <= NUM_BN254_ACCUMULATOR + 2 {
            return Err(EvmProofConversionError::InvalidLengthInstances(
                instances.len(),
            ));
        }

        // instances[0..12] are the KZG accumulator
        let accumulator = instances[0..NUM_BN254_ACCUMULATOR]
            .iter()
            .flat_map(|f| f.to_bytes())
            .collect::<Vec<_>>();

        // Reverse each 32-byte chunk for big-endian EVM format
        let mut evm_accumulator = Vec::with_capacity(accumulator.len());
        accumulator
            .chunks(BN254_BYTES)
            .for_each(|chunk| evm_accumulator.extend(chunk.iter().rev().copied()));

        // instances[12] and [13] are Fr values encoding commits.
        // Fr::to_bytes() returns 32 bytes in little-endian; CommitBytes expects big-endian.
        let mut app_exe_bytes = instances[NUM_BN254_ACCUMULATOR].to_bytes();
        app_exe_bytes.reverse();
        let mut app_vm_bytes = instances[NUM_BN254_ACCUMULATOR + 1].to_bytes();
        app_vm_bytes.reverse();

        let user_public_values = instances[NUM_BN254_ACCUMULATOR + 2..]
            .iter()
            .map(|f| {
                // Each user public value is a single byte stored in the least significant position
                f.to_bytes()[0]
            })
            .collect::<Vec<u8>>();

        let app_commit = AppExecutionCommit {
            app_exe_commit: CommitBytes::try_new(app_exe_bytes)?,
            app_vm_commit: CommitBytes::try_new(app_vm_bytes)?,
        };

        Ok(Self {
            version: format!("v{OPENVM_VERSION}"),
            app_commit,
            user_public_values,
            proof_data: ProofData {
                accumulator: evm_accumulator,
                proof,
            },
        })
    }
}

/// Convert `EvmProof` → `RawEvmProof`. Fallible because `evm_proof` may be untrusted.
#[cfg(feature = "evm-prove")]
impl TryFrom<EvmProof> for openvm_static_verifier::keygen::RawEvmProof {
    type Error = EvmProofConversionError;

    fn try_from(evm_proof: EvmProof) -> Result<Self, Self::Error> {
        use openvm_static_verifier::Fr;

        fn to_fr(le_bytes: &[u8; 32]) -> Result<Fr, EvmProofConversionError> {
            Option::from(Fr::from_bytes(le_bytes))
                .ok_or(EvmProofConversionError::NonCanonicalScalar)
        }

        let EvmProof {
            app_commit,
            user_public_values,
            proof_data,
            version: _,
        } = evm_proof;

        let ProofData { accumulator, proof } = proof_data;

        if !accumulator.len().is_multiple_of(BN254_BYTES) {
            return Err(EvmProofConversionError::InvalidAccumulatorLength(
                accumulator.len(),
            ));
        }

        // Reverse each 32-byte chunk from big-endian (EVM) to little-endian (Fr)
        let mut reversed_accumulator = Vec::with_capacity(accumulator.len());
        accumulator
            .chunks(BN254_BYTES)
            .for_each(|chunk| reversed_accumulator.extend(chunk.iter().rev().copied()));

        // CommitBytes is big-endian; Fr::from_bytes expects little-endian
        let mut app_exe_bytes = *app_commit.app_exe_commit.as_slice();
        app_exe_bytes.reverse();
        let app_exe_fr = to_fr(&app_exe_bytes)?;

        let mut app_vm_bytes = *app_commit.app_vm_commit.as_slice();
        app_vm_bytes.reverse();
        let app_vm_fr = to_fr(&app_vm_bytes)?;

        let user_pvs_frs: Vec<Fr> = user_public_values
            .into_iter()
            .map(|byte| {
                let mut bytes = [0u8; 32];
                bytes[0] = byte;
                to_fr(&bytes)
            })
            .collect::<Result<_, _>>()?;

        // Reconstruct instances: accumulator + commits + user PVs
        let mut instances = Vec::new();
        for chunk in reversed_accumulator.chunks(BN254_BYTES) {
            // Length checked above, so every chunk is full-width.
            let c: [u8; 32] = chunk.try_into().unwrap();
            instances.push(to_fr(&c)?);
        }
        instances.push(app_exe_fr);
        instances.push(app_vm_fr);
        instances.extend(user_pvs_frs);

        Ok(openvm_static_verifier::keygen::RawEvmProof { instances, proof })
    }
}

// =================== Non-EVM types ===================

/// Struct purely for encoding and decoding of [VmStarkProof].
#[serde_as]
#[derive(Clone, Debug, Deserialize, Serialize, Encode, Decode)]
pub struct VersionedVmStarkProof {
    /// The openvm major and minor version v{}.{}. The proof format will not change on patch
    /// versions.
    pub version: String,
    #[serde_as(as = "serde_with::hex::Hex")]
    pub proof: Vec<u8>,
    #[serde_as(as = "serde_with::hex::Hex")]
    pub user_pvs_proof: Vec<u8>,
    #[serde(default)]
    #[serde_as(as = "Option<serde_with::hex::Hex>")]
    pub deferral_merkle_proofs: Option<Vec<u8>>,
}

impl VersionedVmStarkProof {
    pub fn new(proof: VmStarkProof) -> Result<Self> {
        Ok(Self {
            version: format!("v{}", OPENVM_VERSION),
            proof: proof.inner.encode_to_vec()?,
            user_pvs_proof: {
                let mut buf = Vec::new();
                proof.user_pvs_proof.encode::<crate::SC, _>(&mut buf)?;
                buf
            },
            deferral_merkle_proofs: proof
                .deferral_merkle_proofs
                .map(|ref dmp| {
                    let mut buf = Vec::new();
                    dmp.encode(&mut buf)?;
                    Ok::<_, std::io::Error>(buf)
                })
                .transpose()?,
        })
    }

    /// Decodes into a [VmStarkProof], bounding the proof shape by the vk and baseline.
    pub fn decode_using_vk(
        self,
        mvk: &MultiStarkVerifyingKey<crate::SC>,
        baseline: &VerificationBaseline,
    ) -> Result<VmStarkProof, std::io::Error> {
        let VersionedVmStarkProof {
            proof,
            user_pvs_proof,
            deferral_merkle_proofs,
            ..
        } = self;
        Ok(VmStarkProof {
            inner: Proof::<crate::SC>::decode_from_bytes_using_vk(&mvk.inner, &proof)?,
            user_pvs_proof: decode_user_pvs_proof(&mut user_pvs_proof.as_slice(), baseline)?,
            deferral_merkle_proofs: deferral_merkle_proofs
                .map(|bytes| decode_deferral_merkle_proofs(&mut bytes.as_slice(), baseline))
                .transpose()?,
        })
    }
}

/// The VM-specific, executable-independent subset of a [VerificationBaseline]: every field except
/// `program_commit`, `initial_state`, and `initial_pc`, all derived from the VM config and the
/// aggregation parameters. Two proofs verified against baselines with equal [VmBaseline]s were
/// generated by the same VM and aggregation pipeline.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VmBaseline {
    /// See [VerificationBaseline::memory_dimensions].
    pub memory_dimensions: MemoryDimensions,
    /// See [VerificationBaseline::num_user_pvs].
    pub num_user_pvs: usize,
    /// See [VerificationBaseline::app_vk_commit].
    pub app_vk_commit: VkCommit<crate::F>,
    /// See [VerificationBaseline::leaf_vk_commit].
    pub leaf_vk_commit: VkCommit<crate::F>,
    /// See [VerificationBaseline::internal_for_leaf_vk_commit].
    pub internal_for_leaf_vk_commit: VkCommit<crate::F>,
    /// See [VerificationBaseline::internal_recursive_vk_commit].
    pub internal_recursive_vk_commit: VkCommit<crate::F>,
    /// See [VerificationBaseline::expected_def_hook_commit].
    pub expected_def_hook_commit: Option<Digest>,
}

impl From<&VerificationBaseline> for VmBaseline {
    /// Extracts the VM-specific subset of a baseline, dropping the executable-specific fields.
    fn from(baseline: &VerificationBaseline) -> Self {
        let &VerificationBaseline {
            program_commit: _,
            initial_state: _,
            initial_pc: _,
            memory_dimensions,
            num_user_pvs,
            app_vk_commit,
            leaf_vk_commit,
            internal_for_leaf_vk_commit,
            internal_recursive_vk_commit,
            expected_def_hook_commit,
        } = baseline;
        Self {
            memory_dimensions,
            num_user_pvs,
            app_vk_commit,
            leaf_vk_commit,
            internal_for_leaf_vk_commit,
            internal_recursive_vk_commit,
            expected_def_hook_commit,
        }
    }
}

// =================== Verification baseline JSON types ===================

/// Hex-formatted [`VkCommit`] for JSON serialization.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VkCommitJson {
    pub cached_commit: CommitBytes,
    pub vk_pre_hash: CommitBytes,
}

/// Hex-formatted [`VerificationBaseline`] for JSON serialization.
///
/// Mirrors [`VerificationBaseline`] but serializes all commit fields as `0x`-prefixed hex strings,
/// consistent with [`AppExecutionCommit`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VerificationBaselineJson {
    pub program_commit: CommitBytes,
    pub initial_state: CommitBytes,
    pub initial_pc: F,
    pub memory_dimensions: MemoryDimensions,
    pub num_user_pvs: usize,
    pub app_vk_commit: VkCommitJson,
    pub leaf_vk_commit: VkCommitJson,
    pub internal_for_leaf_vk_commit: VkCommitJson,
    pub internal_recursive_vk_commit: VkCommitJson,
    pub expected_def_hook_commit: Option<CommitBytes>,
}

impl From<VerificationBaseline> for VerificationBaselineJson {
    fn from(b: VerificationBaseline) -> Self {
        let vk = |d: VkCommit<crate::F>| VkCommitJson {
            cached_commit: CommitBytes::from(d.cached_commit),
            vk_pre_hash: CommitBytes::from(d.vk_pre_hash),
        };
        Self {
            program_commit: CommitBytes::from(b.program_commit),
            initial_state: CommitBytes::from(b.initial_state),
            initial_pc: b.initial_pc,
            memory_dimensions: b.memory_dimensions,
            num_user_pvs: b.num_user_pvs,
            app_vk_commit: vk(b.app_vk_commit),
            leaf_vk_commit: vk(b.leaf_vk_commit),
            internal_for_leaf_vk_commit: vk(b.internal_for_leaf_vk_commit),
            internal_recursive_vk_commit: vk(b.internal_recursive_vk_commit),
            expected_def_hook_commit: b.expected_def_hook_commit.map(CommitBytes::from),
        }
    }
}

impl From<VerificationBaselineJson> for VerificationBaseline {
    fn from(b: VerificationBaselineJson) -> Self {
        use openvm_verify_stark_host::pvs::VkCommit;
        let vk = |d: VkCommitJson| VkCommit {
            cached_commit: d.cached_commit.into(),
            vk_pre_hash: d.vk_pre_hash.into(),
        };
        Self {
            program_commit: b.program_commit.into(),
            initial_state: b.initial_state.into(),
            initial_pc: b.initial_pc,
            memory_dimensions: b.memory_dimensions,
            num_user_pvs: b.num_user_pvs,
            app_vk_commit: vk(b.app_vk_commit),
            leaf_vk_commit: vk(b.leaf_vk_commit),
            internal_for_leaf_vk_commit: vk(b.internal_for_leaf_vk_commit),
            internal_recursive_vk_commit: vk(b.internal_recursive_vk_commit),
            expected_def_hook_commit: b.expected_def_hook_commit.map(|c| c.into()),
        }
    }
}

#[cfg(test)]
#[cfg(feature = "perf-metrics")]
mod tests {
    use std::sync::Mutex;

    use super::*;

    /// This test mutates the process-wide `GUEST_SYMBOLS_PATH` variable.
    static ENV_LOCK: Mutex<()> = Mutex::new(());

    fn fib_elf_bytes() -> Vec<u8> {
        let path = format!(
            "{}/../../benchmarks/guest/fibonacci/elf/openvm-fibonacci-program.elf",
            env!("CARGO_MANIFEST_DIR")
        );
        std::fs::read(&path).unwrap_or_else(|e| panic!("failed to read fixture {path}: {e}"))
    }

    fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
        if let Some(s) = payload.downcast_ref::<&str>() {
            s.to_string()
        } else if let Some(s) = payload.downcast_ref::<String>() {
            s.clone()
        } else {
            panic!("panic payload is not a string");
        }
    }

    #[test]
    fn executable_format_from_elf_bytes_without_guest_symbols_path() {
        let _guard = ENV_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let prev = std::env::var("GUEST_SYMBOLS_PATH").ok();
        std::env::remove_var("GUEST_SYMBOLS_PATH");
        let result = std::panic::catch_unwind(|| ExecutableFormat::from(&fib_elf_bytes()[..]));
        match prev {
            Some(value) => std::env::set_var("GUEST_SYMBOLS_PATH", value),
            None => std::env::remove_var("GUEST_SYMBOLS_PATH"),
        }
        let err = result
            .err()
            .expect("conversion should panic without GUEST_SYMBOLS_PATH");
        let msg = panic_message(err);
        assert!(
            msg.contains("GUEST_SYMBOLS_PATH"),
            "panic should name GUEST_SYMBOLS_PATH, got: {msg}"
        );
        assert!(
            !msg.contains("Invalid ELF"),
            "panic must not blame the ELF bytes, got: {msg}"
        );
    }
}
