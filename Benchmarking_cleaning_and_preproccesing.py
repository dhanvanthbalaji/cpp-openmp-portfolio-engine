# -*- coding: utf-8 -*-
"""
Created on Fri Nov 27 08:06:44 2026

@author: Dhanvanth Balaji
"""
import sys
def median_calculator(lister):
    value = (len(lister)%2) == 0
    median_run = 0.0
    if not value:
        median_run = lister[len(lister)//2]
    else: 
        m_index = len(lister)//2
        median_run = (lister[(m_index -1)] + lister[m_index])/2.0 
    return median_run
def IQR(lister):
    lower_quartile = len(lister)//4
    upper_quartile = 3*len(lister)//4
    return (lister[upper_quartile] - lister[lower_quartile]) 
    
import pandas as pd
df = pd.read_csv("benchmark_results_all.csv", na_values={"block_size": [-1], "no_of_threads":[-1]})
#Inspection of columns
bool_val = False
array = ["run", "stage", "Type", "Duration", "Matrix_Size", "block_size", "no_of_threads", "residuals"]
for i in range(len(df.axes[1])):
    if(df.axes[1][i] not in array): 
        bool_val = True
#inspecting the retainment of stages:
if(len(df["stage"].unique()) == 4):
    print(df["stage"].unique())
    print("\nyes\n")
boolean_value = True
for i in range(len(df["run"])):
    if(df["run"][i] != df["run"][i]):
        boolean_value = False
        print("NO:- There is NaN values for runs\n")
if boolean_value == True:
    print("Yes:- Great! This specific run of the engine.pyd works and have all runs w/o NAN values\n")
    
print(df["Type"].unique())
array = df["Type"].unique()
count_Dur = 0;
count_type = 0;
count_res_type = 0
count_res_0 = 0
count_res_inf = 0
for i in array:
    for j in range(len(df)):
        if(df["Type"][j] == i):
            if(df["Duration"][j] != df["Duration"][j]):
                print(f"Duration of {i} type in {j}th column is wrong\n")
                count_type+=1
            if(df["Duration"][j] < 0):
                print("Duration value is invalid as it is negative in nature")
                count_Dur+=1
            
            if(df["residuals"][j] != df["residuals"][j]):
                print(f"Residuals of {i} type in {j}th column is wrong\n")
                count_res_type+=1
            if(df["residuals"][j] < 0):
                print(f"Residuals of {i} type in {j}th column is >= 0\n")
                count_res_0+=1
            if(df["residuals"][j] == float("inf")):
                print(f"Residuals of {i}th type in {j}th column is inf\n")
                count_res_inf+=1
        
print(f"The count of invalid Durations is: {count_Dur}\n")
print(f"The count of NAN Durations is: {count_type}\n")
print(f"The count of NAN Residual is: {count_res_type}\n")
print(f"The count of Negative Residual is: {count_res_0}\n")
print(f"The count of inf Residual is: {count_res_inf}\n")
final = True
if(bool_val == (not boolean_value) == count_Dur == count_type == count_res_0 == count_res_inf == count_res_type == 0):
    print("All parameters for calculations are plausible for the benchmarking now we will begin with teh remainder of the cleaning:")
else:
    print("No stop...........think\n")    
    final = False
if(final == True):
    max_res = float("-inf")
    for i in range(len(df["residuals"])):
        if(max_res < df["residuals"][i]):
            max_res = df["residuals"][i]
    if(max_res < 1e-12):
        print("Residuals are properly calculated and is a reasonable amount for effienct openMP procedures proved!\n")
#The dataframe has to be split into the 1st warmup and then the rest:
df_warmup = df[df["run"] == 1]
df_true = df[df["run"] >= 2]
durations_warmup = list(df_warmup["Duration"])
durations = list(df_true["Duration"])
durations.sort()
durations_warmup.sort()
median_warmup = median_calculator(durations_warmup)
median_run = median_calculator(durations)
print(f"The preliminary test run median value is: {median_warmup}\n")
print(f"The main run median value is: {median_run}\n")
df_run_comp = df_true.copy()
boool = False
if(df_run_comp["Duration"] >= 0).all():
    boool = True
if(boool is not True):
    print("The values in the set are below zero for duration. Try to get a better benchmarking csv\n")
    sys.exit()
  
families = []
for i in df_run_comp["Type"]:
    if "Cholesky" in i:
        families.append("Cholesky")
    elif "LU" in i:
        families.append("LU")
family_series = pd.Series(families, index = df_run_comp.index, name = "Family")
df_run_comp["Family"] = family_series
gflops = []
for i in range(len(df_run_comp)):
    if(df_run_comp["Family"].iloc[i] == "Cholesky"):
        gflops.append(((df_run_comp["Matrix_Size"].iloc[i]**3)/3)/(df_run_comp["Duration"].iloc[i]*10**9))
    elif(df_run_comp["Family"].iloc[i] == "LU"):
        gflops.append(((2*df_run_comp["Matrix_Size"].iloc[i]**3)/3)/(df_run_comp["Duration"].iloc[i]*10**9))
GFLOPS = pd.Series(gflops, index = df_run_comp.index, name = "GFLOPS")
df_run_comp["GFLOPS"] = GFLOPS
speedup = []
stage_1 = (df_run_comp[df_run_comp["stage"] == "stage_1_Block"].reset_index(drop = True)).copy() 
stage_2 = (df_run_comp[df_run_comp["stage"] == "Stage_2_Matrix"].reset_index(drop = True)).copy()
stage_3 = (df_run_comp[df_run_comp["stage"] == "Stage_3_Thread"].reset_index(drop = True)).copy()
stage_4 = (df_run_comp[df_run_comp["stage"] == "Stage_4_LAPACK_COMP"].reset_index(drop = True)).copy()

#Stage 1 speedup:
speedup = []
serial_cholesky = 0.0
serial_LU = 0.0
for i in stage_1["run"].unique():
    run_df = stage_1[stage_1["run"] == i]
    for j in range(len(run_df["Type"])):
        if(("Serial" in str(run_df["Type"].iloc[j])) and run_df["Family"].iloc[j] == "Cholesky"):
            serial_cholesky = run_df["Duration"].iloc[j]
        elif(("Serial" in str(run_df["Type"].iloc[j])) and run_df["Family"].iloc[j] == "LU"):
            serial_LU = run_df["Duration"].iloc[j]
    for j in range(len(run_df["Type"])):
        if(run_df["Family"].iloc[j] == "Cholesky"):
            speedup.append(serial_cholesky/run_df["Duration"].iloc[j])
        elif(run_df["Family"].iloc[j] == "LU"):
            speedup.append(serial_LU/run_df["Duration"].iloc[j])
serial_stage_1 = pd.Series(speedup, index = stage_1.index, name = "Speedup")
stage_1["Speedup"] = serial_stage_1

#Stage 2 speedup:
speedup = []
idx = []
for i in stage_2["run"].unique():
    run_df = stage_2[stage_2["run"] == i]
    for j in run_df["Matrix_Size"].unique():
        serial_cholesky_sub = 0.0
        serial_LU_sub = 0.0
        for k in range(len(run_df["Type"])): 
            if(("Serial" in str(run_df["Type"].iloc[k])) and (run_df["Family"].iloc[k] == "Cholesky") and (run_df["Matrix_Size"].iloc[k] == j)):
                serial_cholesky_sub = run_df["Duration"].iloc[k]
                
            if(("Serial" in str(run_df["Type"].iloc[k])) and (run_df["Family"].iloc[k] == "LU") and (run_df["Matrix_Size"].iloc[k] == j)):
                serial_LU_sub = run_df["Duration"].iloc[k]
        for k in range(len(run_df["Type"])):
            if((run_df["Family"].iloc[k] == "Cholesky") and (run_df["Matrix_Size"].iloc[k] == j)): 
                speedup.append(serial_cholesky_sub/run_df["Duration"].iloc[k])
                idx.append(run_df.index[k])
            elif((run_df["Family"].iloc[k] == "LU") and (run_df["Matrix_Size"].iloc[k] == j)):
                speedup.append(serial_LU_sub/run_df["Duration"].iloc[k])
                idx.append(run_df.index[k])
serial_stage_2 = pd.Series(speedup, index = idx, name = "Speedup")
stage_2["Speedup"] = serial_stage_2

#Stage 3 speedup:
self_speedup = []
for i in stage_3["run"].unique():
    run_df = stage_3[stage_3["run"] == i]
    val = 0.0
    self_val = {}
    for j in range(len(run_df["Family"])):
        if(("Serial Cholesky" in str(run_df["Type"].iloc[j])) and run_df["no_of_threads"].iloc[j] == 1):
            self_val["Serial Cholesky"] = run_df["Duration"].iloc[j]
        elif(("Serial LU" in str(run_df["Type"].iloc[j])) and run_df["no_of_threads"].iloc[j] == 1):
            self_val["Serial LU"] = run_df["Duration"].iloc[j]
        elif(("Blocked Cholesky" in str(run_df["Type"].iloc[j])) and run_df["no_of_threads"].iloc[j] == 1):
            self_val["Blocked Cholesky"] = run_df["Duration"].iloc[j]
        elif(("Blocked LU" in str(run_df["Type"].iloc[j])) and run_df["no_of_threads"].iloc[j] == 1):
            self_val["Blocked LU"] = run_df["Duration"].iloc[j]
        elif(("Unblocked Cholesky" in str(run_df["Type"].iloc[j])) and run_df["no_of_threads"].iloc[j] == 1):
            self_val["Unblocked Cholesky"] = run_df["Duration"].iloc[j]   
        elif(("Unblocked LU" in str(run_df["Type"].iloc[j])) and run_df["no_of_threads"].iloc[j] == 1):
            self_val["Unblocked LU"] = run_df["Duration"].iloc[j] 
        
        if(("Serial Cholesky" in str(run_df["Type"].iloc[j]))):
            self_speedup.append(self_val["Serial Cholesky"]/run_df["Duration"].iloc[j])
        elif(("Serial LU" in str(run_df["Type"].iloc[j]))):
            self_speedup.append(self_val["Serial LU"]/run_df["Duration"].iloc[j])
        elif(("Blocked Cholesky" in str(run_df["Type"].iloc[j]))):
            self_speedup.append(self_val["Blocked Cholesky"]/run_df["Duration"].iloc[j])
        elif(("Blocked LU" in str(run_df["Type"].iloc[j]))):
            self_speedup.append(self_val["Blocked LU"]/run_df["Duration"].iloc[j])
        elif(("Unblocked Cholesky" in str(run_df["Type"].iloc[j]))):
            self_speedup.append(self_val["Unblocked Cholesky"]/run_df["Duration"].iloc[j])
        elif(("Unblocked LU" in str(run_df["Type"].iloc[j]))):
            self_speedup.append(self_val["Unblocked LU"]/run_df["Duration"].iloc[j])
        

serial_stage_3 = pd.Series(self_speedup, index = stage_3.index, name = "Speedup")
stage_3["Speedup"] = serial_stage_3


#stage 4: LAPACK and mine    
speedup = []
idx= []
for i in stage_4["run"].unique():
    run_df = stage_4[stage_4["run"] == i]
    for j in stage_4["Matrix_Size"].unique():
        serial_LU = 0
        serial_Cholesky = 0 
        for k in range(len(run_df["Type"])):
            if("LU" in run_df["Type"].iloc[k] and run_df["Matrix_Size"].iloc[k] == j and ("LAPACK" in run_df["Type"].iloc[k])):
                serial_LU = run_df["Duration"].iloc[k]
            if("Cholesky" in run_df["Type"].iloc[k] and run_df["Matrix_Size"].iloc[k]== j and ("LAPACK" in run_df["Type"].iloc[k])):
                serial_Cholesky = run_df["Duration"].iloc[k]
        for k in range(len(run_df["Type"])):
            if("LU" in run_df["Type"].iloc[k] and run_df["Matrix_Size"].iloc[k] == j):
                speedup.append(serial_LU/run_df["Duration"].iloc[k])
                idx.append(run_df.index[k])
            if("Cholesky" in run_df["Type"].iloc[k] and run_df["Matrix_Size"].iloc[k]== j):
                speedup.append(serial_Cholesky/run_df["Duration"].iloc[k])
                idx.append(run_df.index[k])
serial_stage_4 = pd.Series(speedup, index = idx, name = "Speedup")
stage_4["Speedup"] = serial_stage_4


#Median and IQR across all stages:
#Stage 1 Duration:
median_col = []
IQR_col = []
    
for t in range(len(stage_1)):    
    med_list = []
    IQR_list = []
    for j in range(len(stage_1["block_size"].unique())):
        lister = []
        for k in range(len(stage_1["Type"])):
            if((str(stage_1["block_size"].iloc[k]) == str(stage_1["block_size"].unique()[j])) and (stage_1["Type"].iloc[k] == stage_1["Type"].iloc[t])):
                lister.append(stage_1["Speedup"].iloc[k])
        if(len(lister) > 0):
            lister.sort()
            median_val = median_calculator(lister)
            IQR_val = IQR(lister)
            med_list.append(median_val)
            IQR_list.append(IQR_val)
        else:
            IQR_list.append(0.0)
            med_list.append(0.0)
    
      
    for i in range(len(stage_1["block_size"].unique())):
        if(str(stage_1["block_size"].iloc[t]) == str(stage_1["block_size"].unique()[i])):
            median_col.append(med_list[i])
            IQR_col.append(IQR_list[i])
median_series = pd.Series(median_col, index = stage_1.index, name = "Median")
IQR_series = pd.Series(IQR_col, index = stage_1.index, name = "IQR")
stage_1["Median"] = median_series
stage_1["IQR"] = IQR_series

#Stage 2:
#Bin of matrix size
upper_bound = max(stage_2["Matrix_Size"]) + 256.0
lower_bound = min(stage_2["Matrix_Size"])
no_of_bins = int((upper_bound - lower_bound)/256.0)+1
range_of_bins_x = []
current_val = lower_bound
for i in range(no_of_bins):
    range_of_bins_x.append(current_val)
    current_val += 256.0
bins_val = []
for i in range(len(stage_2)):
    for j in range(1, len(range_of_bins_x)):
        if((stage_2["Matrix_Size"].iloc[i] >= range_of_bins_x[(j-1)]) and (stage_2["Matrix_Size"].iloc[i] < range_of_bins_x[j])):
            bins_val.append(range_of_bins_x[j])
Bins_Series = pd.Series(bins_val, index = stage_2.index)
stage_2["Bins"] = pd.DataFrame(Bins_Series, index = stage_2.index)

median_col = []
IQR_col = []
bins_u = stage_2["Bins"].unique()
for t in range(len(stage_2)):
    med_list = []
    IQR_list = []
    for j in range(len(bins_u)):
        lister = []
        for k in range(len(stage_2["Type"])):
            if(str(stage_2["Bins"].iloc[k]) == str(bins_u[j]) and (stage_2["Type"].iloc[k] == stage_2["Type"].iloc[t])):
                lister.append(stage_2["Speedup"].iloc[k])
        if(len(lister)>0):
            lister.sort()
            median_val = median_calculator(lister)
            IQR_val = IQR(lister)
            med_list.append(median_val)
            IQR_list.append(IQR_val)
        else:
            med_list.append(0.0)
            IQR_list.append(0.0)
       
    for i in range(len(bins_u)):
        if(str(stage_2["Bins"].iloc[t]) == str(stage_2["Bins"].unique()[i])):
            median_col.append(med_list[i])
            IQR_col.append(IQR_list[i])
median_bins_series = pd.Series(median_col, index = stage_2.index, name = "Bins_Median")
IQR_bins_series = pd.Series(IQR_col, index = stage_2.index, name = "Bins_IQR")
stage_2["Bins_Median"] = median_bins_series
stage_2["Bins_IQR"] = IQR_bins_series




#Stage 3
median_col = []
IQR_col = []

for t in range(len(stage_3)):
    med_list = []
    IQR_list = []
    for j in range(len(stage_3["no_of_threads"].unique())):
        lister = []
        for k in range(len(stage_3["Type"])):
            if(str(stage_3["no_of_threads"].iloc[k]) == str(stage_3["no_of_threads"].unique()[j]) and (stage_3["Type"].iloc[k] == stage_3["Type"].iloc[t])):
                lister.append(stage_3["Speedup"].iloc[k])
        lister.sort()
        if(len(lister) > 0):
            median_val = median_calculator(lister)
            IQR_val = IQR(lister)
            med_list.append(median_val)
            IQR_list.append(IQR_val)
        else:
            IQR_list.append(0.0)
            med_list.append(0.0)
    
        
    for i in range(len(stage_3["no_of_threads"].unique())):
        if(str(stage_3["no_of_threads"].iloc[t]) == str(stage_3["no_of_threads"].unique()[i])):
            median_col.append(med_list[i])
            IQR_col.append(IQR_list[i])
median_series = pd.Series(median_col, index = stage_3.index, name = "Median")
IQR_series = pd.Series(IQR_col, index = stage_3.index, name = "IQR")
stage_3["Median"] = median_series
stage_3["IQR"] = IQR_series
stage_3["Efficiency"] = stage_3["Speedup"]/stage_3["no_of_threads"]
#Stage 4
#bins
stage_4_all = stage_4
all_bins = pd.Series(0.0, index = stage_4_all.index)
for m in stage_4["run"].unique():  
    stage_4 = stage_4_all[stage_4_all["run"] == m]
    list_bef_chol = []
    list_bef_LU = []
    for i in range(len(stage_4["Matrix_Size"])):
        if ((stage_4["Matrix_Size"].iloc[i] not in list_bef_chol) and (stage_4["Family"].iloc[i] == "Cholesky")):
            list_bef_chol.append(stage_4["Matrix_Size"].iloc[i])
        elif((stage_4["Matrix_Size"].iloc[i] not in list_bef_LU) and (stage_4["Family"].iloc[i] == "LU")):
            list_bef_LU.append(stage_4["Matrix_Size"].iloc[i])
    list_bef_LU.sort()
    list_bef_chol.sort()
    median_LU = round(median_calculator(list_bef_LU))
    median_Cholesky = round(median_calculator(list_bef_chol))
    list_percentages = [(1-0.15), (1-0.075) , 1 , (1+0.075), (1+0.15)]
    LU = []
    Cholesky = []
    for i in range(len(list_percentages)):
        LU.append((median_LU*list_percentages[i]))
        Cholesky.append((median_Cholesky*list_percentages[i]))
    bins_value = []
    for i in range(len(stage_4)):
        if(stage_4["Family"].iloc[i] == "Cholesky"):
            for j in range(len(Cholesky)-1):
                if(stage_4["Matrix_Size"].iloc[i] > Cholesky[j] and stage_4["Matrix_Size"].iloc[i] <= Cholesky[j+1]):
                    bins_val = Cholesky[j+1]
                elif(stage_4["Matrix_Size"].iloc[i] <= Cholesky[0]):
                    bins_val = Cholesky[0]
                elif(stage_4["Matrix_Size"].iloc[i] > Cholesky[len(Cholesky)-1]):
                    bins_val = Cholesky[len(Cholesky)-1]
                else:
                    continue
                bins_val = round(bins_val/median_Cholesky, 3)
        elif(stage_4["Family"].iloc[i] == "LU"):
            for j in range(len(LU)-1):
                if(stage_4["Matrix_Size"].iloc[i] > LU[j] and stage_4["Matrix_Size"].iloc[i] <= LU[j+1]):
                    bins_val = LU[j+1]
                elif(stage_4["Matrix_Size"].iloc[i] <= LU[0]):
                    bins_val = LU[0]
                elif(stage_4["Matrix_Size"].iloc[i] > LU[len(LU)-1]):
                    bins_val = LU[len(LU)-1]
                else:
                    continue
                bins_val = round(bins_val/median_LU, 3)
        bins_value.append(bins_val)
    Bin_1 = pd.Series(bins_value, index = stage_4.index, name = "Bin_1")
    all_bins.loc[stage_4.index] = Bin_1
stage_4 = stage_4_all
stage_4["Bins"] = all_bins

median_col = []
IQR_col = []

for t in range(len(stage_4)):
    med_list = []
    IQR_list = []
    for j in range(len(stage_4["Bins"].unique())):
        lister = []
        for k in range(len(stage_4["Type"])):
            if(str(stage_4["Bins"].iloc[k]) == str(stage_4["Bins"].unique()[j]) and (stage_4["Type"].iloc[k] == stage_4["Type"].iloc[t])):
                lister.append(stage_4["Speedup"].iloc[k])
        lister.sort()
        if(len(lister) > 0):
            median_val = median_calculator(lister)
            IQR_val = IQR(lister)
            med_list.append(median_val)
            IQR_list.append(IQR_val)
        else:
            IQR_list.append(0.0)
            med_list.append(0.0)
        
    for i in range(len(stage_4["Bins"].unique())):
        if(str(stage_4["Bins"].iloc[t]) == str(stage_4["Bins"].unique()[i])):
            median_col.append(med_list[i])
            IQR_col.append(IQR_list[i])
median_series = pd.Series(median_col, index = stage_4.index, name = "Median")
IQR_series = pd.Series(IQR_col, index = stage_4.index, name = "IQR")
stage_4["Median"] = median_series
stage_4["IQR"] = IQR_series
stage_4["%_of_LAPACK"] = stage_4["Speedup"]*100.0
print(stage_4["Bins"].value_counts())
stage_1.to_csv("clean_stage_1.csv", index=False)
stage_2.to_csv("clean_stage_2.csv", index=False)
stage_3.to_csv("clean_stage_3.csv", index=False)
stage_4.to_csv("clean_stage_4.csv", index=False)