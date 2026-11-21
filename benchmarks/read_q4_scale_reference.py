from pathlib import Path
p=Path(r"N:\Downloads\archive(1)\braincpp_openwebui_package\ggml\src\ggml-quants.c")
s=p.read_text(encoding="utf-8",errors="replace").splitlines()
for i,line in enumerate(s):
 if "get_scale_min_k4(" in line and ("static" in line or "inline" in line):
  print("SCALE_FUNC_FOUND",i+1)
  print("\n".join(f"{j+1}: {s[j]}" for j in range(i,min(len(s),i+28))))
  break
