//! CPU kernel operations.

pub mod attention;
pub mod dispatch;
pub mod embed;
pub mod elementwise;
pub mod matmul;
pub mod matmul_par;
pub mod quant_q4;
pub mod quant_q8;
pub mod softmax;
pub mod norm;
pub mod rope;
