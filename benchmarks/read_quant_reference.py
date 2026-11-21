from pathlib import Path
p=Path(r"N:\Downloads\archive(1)\braincpp_openwebui_package\ggml\src\ggml-quants.c")
ls=p.read_text(encoding="utf-8",errors="replace").splitlines()
for lo,hi in ((2545,2599),(2968,3038)):
 print("====",p.name,lo,hi,"====")
 for n in range(lo,hi+1):
  print(str(n)+": "+ls[n-1])
