use anyhow::{Context, Result};
use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use rand::rngs::OsRng;
use std::fs;
use std::path::Path;

/// Cryptographic identity for a decentralized FieldLog node.
/// Uses Ed25519 so every journal manifest and log event is verifiable by future peers.
#[derive(Clone)]
pub struct NodeIdentity {
    signing_key: SigningKey,
}

impl NodeIdentity {
    /// Load an existing 32-byte Ed25519 seed from `path`, or generate and persist a new one.
    pub fn load_or_create(path: &Path) -> Result<Self> {
        if path.exists() {
            let raw = fs::read_to_string(path)
                .with_context(|| format!("failed reading node identity at {}", path.display()))?;
            let bytes = hex::decode(raw.trim()).context("invalid hex in identity.key")?;
            let arr: [u8; 32] = bytes
                .try_into()
                .map_err(|_| anyhow::anyhow!("identity.key must be 32 bytes"))?;
            let signing_key = SigningKey::from_bytes(&arr);
            Ok(Self { signing_key })
        } else {
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent)?;
            }
            let signing_key = SigningKey::generate(&mut OsRng);
            let encoded = hex::encode(signing_key.to_bytes());
            fs::write(path, encoded)
                .with_context(|| format!("failed writing node identity at {}", path.display()))?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
            }
            Ok(Self { signing_key })
        }
    }

    /// Hex-encoded 32-byte Ed25519 public key (acts as the decentralized node ID).
    pub fn node_id(&self) -> String {
        hex::encode(self.signing_key.verifying_key().to_bytes())
    }

    #[allow(dead_code)]
    pub fn verifying_key(&self) -> VerifyingKey {
        self.signing_key.verifying_key()
    }

    /// Sign arbitrary bytes and return hex-encoded 64-byte Ed25519 signature.
    pub fn sign_hex(&self, payload: &[u8]) -> String {
        let sig: Signature = self.signing_key.sign(payload);
        hex::encode(sig.to_bytes())
    }

    /// Verify a hex-encoded signature against a hex-encoded public key.
    #[allow(dead_code)]
    pub fn verify_hex(public_key_hex: &str, payload: &[u8], signature_hex: &str) -> Result<bool> {
        let pk_bytes = hex::decode(public_key_hex)?;
        let sig_bytes = hex::decode(signature_hex)?;
        let pk_arr: [u8; 32] = pk_bytes
            .try_into()
            .map_err(|_| anyhow::anyhow!("invalid pubkey length"))?;
        let sig_arr: [u8; 64] = sig_bytes
            .try_into()
            .map_err(|_| anyhow::anyhow!("invalid signature length"))?;
        let vk = VerifyingKey::from_bytes(&pk_arr)?;
        let sig = Signature::from_bytes(&sig_arr);
        Ok(vk.verify(payload, &sig).is_ok())
    }
}
