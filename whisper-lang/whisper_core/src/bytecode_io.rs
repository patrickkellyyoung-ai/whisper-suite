//! Versioned `.whc` bytecode files with a CRC32 trailer.

const MAGIC: &[u8; 4] = b"WHC1";
const VERSION: u16 = 1;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WhcFile {
    pub version: u16,
    pub name: String,
    pub code: Vec<u8>,
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for byte in data {
        crc ^= u32::from(*byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

pub fn write_whc(name: &str, code: &[u8]) -> Result<Vec<u8>, String> {
    if name.is_empty() || name.len() > u16::MAX as usize {
        return Err("module name length is invalid".into());
    }
    if code.len() > u32::MAX as usize {
        return Err("bytecode is too large".into());
    }
    let mut out = Vec::with_capacity(16 + name.len() + code.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&(name.len() as u16).to_le_bytes());
    out.extend_from_slice(name.as_bytes());
    out.extend_from_slice(&(code.len() as u32).to_le_bytes());
    out.extend_from_slice(code);
    let sum = crc32(&out);
    out.extend_from_slice(&sum.to_le_bytes());
    Ok(out)
}

pub fn read_whc(bytes: &[u8]) -> Result<WhcFile, String> {
    if bytes.len() < 4 + 2 + 2 + 4 + 4 {
        return Err("truncated whc".into());
    }
    if &bytes[0..4] != MAGIC {
        return Err("bad whc magic".into());
    }
    let body_end = bytes.len() - 4;
    let expected = u32::from_le_bytes(bytes[body_end..].try_into().unwrap());
    let actual = crc32(&bytes[..body_end]);
    if expected != actual {
        return Err(format!("crc mismatch {actual:#x} != {expected:#x}"));
    }
    let version = u16::from_le_bytes(bytes[4..6].try_into().unwrap());
    if version != VERSION {
        return Err(format!("unsupported whc version {version}"));
    }
    let name_len = u16::from_le_bytes(bytes[6..8].try_into().unwrap()) as usize;
    let name_end = 8 + name_len;
    if name_end + 4 > body_end {
        return Err("truncated name".into());
    }
    let name = std::str::from_utf8(&bytes[8..name_end]).map_err(|_| "name is not utf-8".to_string())?;
    let code_len = u32::from_le_bytes(bytes[name_end..name_end + 4].try_into().unwrap()) as usize;
    let code_at = name_end + 4;
    if code_at + code_len != body_end {
        return Err("code length does not match file".into());
    }
    Ok(WhcFile {
        version,
        name: name.to_string(),
        code: bytes[code_at..body_end].to_vec(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_whc() {
        let code = vec![0x01, 0x02, 0x10, 0xff, 0x00];
        let bytes = write_whc("main", &code).unwrap();
        assert!(bytes.windows(4).any(|w| w == b"WHC1"));
        let back = read_whc(&bytes).unwrap();
        assert_eq!(back.version, 1);
        assert_eq!(back.name, "main");
        assert_eq!(back.code, code);
    }

    #[test]
    fn rejects_corruption_and_bad_magic() {
        let mut bytes = write_whc("math", &[9, 8, 7]).unwrap();
        let last = bytes.len() - 8;
        bytes[last] ^= 0x5a;
        assert!(read_whc(&bytes).unwrap_err().contains("crc"));
        bytes[0] = b'X';
        assert!(read_whc(&bytes).is_err());
        assert!(read_whc(&[0, 1, 2]).unwrap_err().contains("truncated"));
    }
}
