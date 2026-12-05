#!/bin/bash
for v in NVIDIA_API_KEY DEEPSEEK_API_KEY OPENROUTER_API_KEY; do
  if [ -n "${!v}" ]; then echo "$v=set"; else echo "$v=unset"; fi
done
echo "--- 启动文件 ---"
for f in "$HOME/.bashrc" "$HOME/.profile" "$HOME/.bash_profile" "$HOME/rag/.env"; do
  [ -f "$f" ] || continue
  names=$(grep -oE '[A-Z_]+API_KEY' "$f" 2>/dev/null | sort -u | tr '\n' ' ')
  [ -n "$names" ] && echo "$f -> $names"
done
echo "--- done ---"
