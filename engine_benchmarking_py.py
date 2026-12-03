import os
os.environ["OMP_PROC_BIND"] = "close"
os.environ["OMP_PLACES"] = "cores"
import sys
os.add_dll_directory(r"C:\OpenBLAS\bin")
sys.path.insert(0,r"C:\Users\Dhanvanth Balaji\source\repos\ASSIGNMENT_1_VAR\x64\Release");
import engine, time, pandas as pd
print(engine.__file__)
print(dir(engine))
start_prac = time.time()
results = engine.Benchmarkingsuite(13);
end_prac = time.time()
print(f"The amount of time for the running of the benchmark is {end_prac - start_prac}")
print(len(results))
stage_names = ["stage_1_Block", "Stage_2_Matrix", "Stage_3_Thread", "Stage_4_LAPACK_COMP"];
rows = []
for i in range(len(results)):
    for j in range(len(stage_names)):
        for k in results[i][j]:
            rows.append(
                {  "run": i + 1,
                  "stage": stage_names[j],
                  "Type" : k.Type,
                  "Duration" : k.time,
                  "Matrix_Size": k.M,
                  "block_size": k.block_size,
                  "no_of_threads": k.no_of_threads,
                  "residuals" : k.residuals
                    })
df= pd.DataFrame(rows)
df.to_csv("benchmark_results_all.csv", index = False)
print(f"Saved benchmark_results_all.csv -> {len(df)} rows")