"""WHISP-237: Native .exe codegen for List<T>, Map<K, V> & Set<T>."""

from __future__ import annotations

from typing import List


def emit_rust_list(elem_type: str, var_name: str, items: List[str]) -> str:
    joined = ", ".join(items)
    return f"let mut {var_name}: Vec<{elem_type}> = vec![{joined}];"


def emit_rust_map(key_type: str, val_type: str, var_name: str) -> str:
    return f"let mut {var_name}: std::collections::HashMap<{key_type}, {val_type}> = std::collections::HashMap::new();"


def emit_rust_set(elem_type: str, var_name: str) -> str:
    return f"let mut {var_name}: std::collections::HashSet<{elem_type}> = std::collections::HashSet::new();"


def emit_rust_push(var_name: str, item_expr: str) -> str:
    return f"{var_name}.push({item_expr});"


def emit_rust_len(var_name: str) -> str:
    return f"{var_name}.len()"


def emit_rust_for_each(item_var: str, collection_var: str, body_lines: List[str]) -> str:
    body = "\n    ".join(body_lines)
    return f"for {item_var} in &{collection_var} {{\n    {body}\n}}"
