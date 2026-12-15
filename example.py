import os
import sys
import numpy as np
os.add_dll_directory(r"C:\OpenBLAS\bin")
sys.path.append(r"x64\Release")
import engine
M = int(np.random.randint(5,50))
N = int(np.random.randint(M + 10, M + 100))
returns = 0.0003 + 0.015*np.random.standard_t(df = 4.0, size = (M,N))
weights = engine.find_finan_preprocessed(N, M, returns.ravel().tolist())
print(weights)