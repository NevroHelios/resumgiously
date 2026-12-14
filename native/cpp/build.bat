@call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
cd /d %~dp0
cl /nologo /O2 /GL /std:c++20 /EHsc /utf-8 /arch:AVX2 /LD fastparse.cpp /Fe:fastparse_cpp.dll /link /LTCG
