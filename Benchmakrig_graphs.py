# -*- coding: utf-8 -*-
"""
Created on Tue Dec  1 17:48:14 2026

@author: Dhanvanth Balaji
"""

import pandas as pd
import matplotlib.pyplot as plt

stage_1_final = pd.read_csv(r"C:\Users\Dhanvanth Balaji\source\repos\ASSIGNMENT_1_VAR\clean_stage_1.csv")
stage_2_final = pd.read_csv(r"C:\Users\Dhanvanth Balaji\source\repos\ASSIGNMENT_1_VAR\clean_stage_2.csv")
stage_3_final = pd.read_csv(r"C:\Users\Dhanvanth Balaji\source\repos\ASSIGNMENT_1_VAR\clean_stage_3.csv")
stage_4_final = pd.read_csv(r"C:\Users\Dhanvanth Balaji\source\repos\ASSIGNMENT_1_VAR\clean_stage_4.csv")

#stage_1_graph
#1a-Comparing the Speedup between the serial and the parallel blocked form across block size for Cholesky and LU
chol_values = stage_1_final[stage_1_final["Type"] == "Parallel Blocked Cholesky"]
LU_values = stage_1_final[stage_1_final["Type"] == "Parallel Blocked LU"]
plt.scatter(chol_values["block_size"], chol_values["Speedup"], color = "blue", marker = "*", alpha = 0.25, label = "Parallel Blocked Cholesky")
plt.scatter(LU_values["block_size"], LU_values["Speedup"], color = "purple", marker = "*", alpha = 0.25, label = "Parallel Blocked LU")
plt.title("Comparing the Speedup between the serial and the parallel blocked form\n across block size for Cholesky and LU")
plt.xlabel("Block sizes (For tiled algorithms solely)")
plt.ylabel("Speedup")



chol_err = chol_values.drop_duplicates("block_size").sort_values("block_size")
LU_err = LU_values.drop_duplicates("block_size").sort_values("block_size")
plt.plot(chol_err["block_size"],chol_err["Median"], color = "blue", linestyle = "-", alpha = 0.20)
plt.plot(LU_err["block_size"],LU_err["Median"],  color = "purple", linestyle = "-", alpha = 0.20)
plt.fill_between(chol_err["block_size"], (chol_err["Median"] + (chol_err["IQR"]/2.0)), (chol_err["Median"] - (chol_err["IQR"]/2.0)), color = "blue", alpha = 0.15)
plt.fill_between(LU_err["block_size"], (LU_err["Median"] + (LU_err["IQR"]/2.0)), (LU_err["Median"] - (LU_err["IQR"]/2.0)), color = "purple", alpha = 0.15)
plt.legend()
plt.savefig("One_A_chart.png", dpi = 150, bbox_inches = "tight")
plt.show()

#1b-
#Cholesky
Blocked_Cholesky = stage_1_final[stage_1_final["Type"] == "Parallel Blocked Cholesky"]
Unblocked_Cholesky = stage_1_final[stage_1_final["Type"] == "Parallel Unblocked Cholesky"]
#LU
Blocked_LU = stage_1_final[stage_1_final["Type"] == "Parallel Blocked LU"]
Unblocked_LU = stage_1_final[stage_1_final["Type"] == "Parallel Unblocked LU"]

plt.boxplot(Blocked_Cholesky["Speedup"], orientation="horizontal", tick_labels = ["Parallel Blocked Cholesky"], positions=[1], showfliers=False)
plt.boxplot(Unblocked_Cholesky["Speedup"], orientation="horizontal", tick_labels = ["Parallel Unblocked Cholesky"], positions=[2], showfliers=False)
plt.boxplot(Blocked_LU["Speedup"], orientation="horizontal", tick_labels = ["Parallel Blocked LU"], positions=[3], showfliers=False)
plt.boxplot(Unblocked_LU["Speedup"], orientation="horizontal", tick_labels = ["Parallel Unblocked LU"], positions=[4], showfliers=False)

import numpy as np
plt.scatter(Blocked_Cholesky["Speedup"],(1 + np.random.uniform(-0.08,0.08,len(Blocked_Cholesky))),marker = "*", color = 'goldenrod', alpha = 0.1, zorder = 3)
plt.scatter(Unblocked_Cholesky["Speedup"],(2 + np.random.uniform(-0.08,0.08,len(Unblocked_Cholesky))), marker = "*", color = 'Blue', alpha = 0.1, zorder = 3)
plt.scatter(Blocked_LU["Speedup"], (3 + np.random.uniform(-0.08,0.08,len(Blocked_LU))),marker = "*", color = 'Orange', alpha = 0.1, zorder = 3)
plt.scatter(Unblocked_LU["Speedup"],(4 + np.random.uniform(-0.08,0.08,len(Unblocked_LU))), marker = "*", color = 'Red', alpha = 0.1, zorder = 3)
plt.axvline(1.0, color = "red", linestyle = "--", label = "Serial Baseline (1.0x)")

plt.xscale("log")
from matplotlib.ticker import LogLocator, StrMethodFormatter, NullFormatter
ax = plt.gca()
ax.xaxis.set_major_locator(LogLocator(base = 10.0, subs = (1,2,5)))
formatter = StrMethodFormatter("{x:g}")
ax.xaxis.set_major_formatter(formatter)
ax.xaxis.set_minor_formatter(NullFormatter())
plt.title("The speedup comparing the different algorithms in the c++ engine")
plt.xlabel("Speedup w.r.t to serial algorthims (in log base 10 scale)")
plt.ylabel("The different algorithms in the engine tested")
plt.legend()
plt.savefig("One_B_chart.png", dpi = 150, bbox_inches = "tight")
plt.show()

#stage_2_graph
#2a
stage_2_serial_lu = stage_2_final[stage_2_final["Type"] == "Serial LU"]
stage_2_p_unblocked_lu = stage_2_final[stage_2_final["Type"] == "Parallel Unblocked LU"]
stage_2_p_blocked_lu = stage_2_final[stage_2_final["Type"] == "Parallel Blocked LU"]



#2b
stage_2_serial_cholesky = stage_2_final[stage_2_final["Type"] == "Serial Cholesky"]
stage_2_p_unblocked_cholesky = stage_2_final[stage_2_final["Type"] == "Parallel Unblocked Cholesky"]
stage_2_p_blocked_cholesky = stage_2_final[stage_2_final["Type"] == "Parallel Blocked Cholesky"]


#plotting 2a
lu_unb = stage_2_p_unblocked_lu.drop_duplicates("Bins").sort_values("Bins")
lu_blk = stage_2_p_blocked_lu.drop_duplicates("Bins").sort_values("Bins")
lu_ser = stage_2_serial_lu.drop_duplicates("Bins").sort_values("Bins")

plt.fill_between(lu_unb["Bins"], (lu_unb["Bins_Median"] - (lu_unb["Bins_IQR"]/2.0)), (lu_unb["Bins_Median"] + (lu_unb["Bins_IQR"]/2.0)), color = "yellow", alpha = 0.15)
plt.fill_between(lu_blk["Bins"], (lu_blk["Bins_Median"] - (lu_blk["Bins_IQR"]/2.0)), (lu_blk["Bins_Median"] + (lu_blk["Bins_IQR"]/2.0)), color = "blue", alpha = 0.15)
plt.fill_between(lu_ser["Bins"], (lu_ser["Bins_Median"] - (lu_ser["Bins_IQR"]/2.0)), (lu_ser["Bins_Median"] + (lu_ser["Bins_IQR"]/2.0)), color = "red", alpha = 0.15)


plt.plot(lu_unb["Bins"], lu_unb["Bins_Median"], linestyle = "solid", color = "orange", label = "Unblocked LU Decomposition")
plt.plot(lu_blk["Bins"], lu_blk["Bins_Median"], linestyle = "solid", color = "#0072B2", label = "Blocked LU Decomposition")
plt.plot(lu_ser["Bins"], lu_ser["Bins_Median"], linestyle = "solid", color = "red", label = "Serial LU Algorithm")

plt.scatter( stage_2_serial_lu["Matrix_Size"],stage_2_serial_lu["Speedup"], c = "red", linestyle = "--", alpha = 0.1)
plt.scatter( stage_2_p_unblocked_lu["Matrix_Size"],stage_2_p_unblocked_lu["Speedup"], c = "orange", marker = "*", alpha = 0.1)
plt.scatter(stage_2_p_blocked_lu["Matrix_Size"],stage_2_p_blocked_lu["Speedup"],  c = "blue", marker = "*", alpha = 0.1)

plt.yscale("log")
ax = plt.gca()
ax.yaxis.set_major_locator(LogLocator(base = 10.0, subs= (1,2,5)))
formatter = StrMethodFormatter("{x:g}")
ax.yaxis.set_major_formatter(formatter)
ax.yaxis.set_minor_formatter(NullFormatter())

plt.title("The speedup of different computational forms of the LU Algorithm")
plt.xlabel("Matrix size (M) in M*M")
plt.ylabel("Speedup w.r.t to the serial LU")
plt.legend()
plt.savefig("Two_A_chart.png", dpi = 150, bbox_inches = "tight")
plt.show()

#plotting 2b
chol_unb = stage_2_p_unblocked_cholesky.drop_duplicates("Bins").sort_values("Bins")
chol_blk = stage_2_p_blocked_cholesky.drop_duplicates("Bins").sort_values("Bins")
chol_ser = stage_2_serial_cholesky.drop_duplicates("Bins").sort_values("Bins")


plt.plot(chol_unb["Bins"], chol_unb["Bins_Median"], linestyle = "solid", color = "goldenrod", label = "Unblocked Cholesky Decomposition")
plt.plot(chol_blk["Bins"], chol_blk["Bins_Median"], linestyle = "solid", color = "#0072B2", label = "Blocked Cholesky Decomposition")
plt.plot(chol_ser["Bins"], chol_ser["Bins_Median"], linestyle = "solid", color = "pink", label = "Serial Cholesky Decomposition")

plt.fill_between(chol_unb["Bins"], (chol_unb["Bins_Median"] - (chol_unb["Bins_IQR"]/2.0)), (chol_unb["Bins_Median"] + (chol_unb["Bins_IQR"]/2.0)), color = "goldenrod", alpha = 0.15)
plt.fill_between(chol_blk["Bins"], (chol_blk["Bins_Median"] - (chol_blk["Bins_IQR"]/2.0)), (chol_blk["Bins_Median"] + (chol_blk["Bins_IQR"]/2.0)), color = "#0072B2", alpha = 0.15)
plt.fill_between(chol_ser["Bins"], (chol_ser["Bins_Median"] - (chol_ser["Bins_IQR"]/2.0)), (chol_ser["Bins_Median"] + (chol_ser["Bins_IQR"]/2.0)), color = "pink", alpha = 0.15)

plt.scatter(stage_2_serial_cholesky["Matrix_Size"],stage_2_serial_cholesky["Speedup"],  c = "pink", linestyle = "--", alpha = 0.1)
plt.scatter(stage_2_p_unblocked_cholesky["Matrix_Size"],stage_2_p_unblocked_cholesky["Speedup"],  c = "goldenrod", marker = "*", alpha = 0.1)
plt.scatter(stage_2_p_blocked_cholesky["Matrix_Size"],stage_2_p_blocked_cholesky["Speedup"], c = "#0072B2", marker = "*", alpha = 0.1)

plt.yscale("log")
ax = plt.gca()
ax.yaxis.set_major_locator(LogLocator(base = 10.0, subs= (1,2,5)))
formatter = StrMethodFormatter("{x:g}")
ax.yaxis.set_major_formatter(formatter)
ax.yaxis.set_minor_formatter(NullFormatter())

plt.title("The speedup of different computational forms of the Cholesky Algorithm")
plt.xlabel("Matrix size (M) in M*M")
plt.ylabel("Speedup w.r.t to the serial Cholesky")
plt.legend()
plt.savefig("Two_B_chart.png", dpi = 150, bbox_inches = "tight")
plt.show()

#stage 3
#Fig 3(a) Cholesky

chol_unb_stage_3 = stage_3_final[stage_3_final["Type"] == "Parallel Unblocked Cholesky"]
chol_blk_stage_3 = stage_3_final[stage_3_final["Type"] == "Parallel Blocked Cholesky"]


chol_unb_stage_31 = stage_3_final[stage_3_final["Type"] == "Parallel Unblocked Cholesky"].drop_duplicates(subset=["no_of_threads"]).sort_values("no_of_threads")
chol_blk_stage_31 = stage_3_final[stage_3_final["Type"] == "Parallel Blocked Cholesky"].drop_duplicates(subset=["no_of_threads"]).sort_values("no_of_threads")

plt.plot(chol_unb_stage_31["no_of_threads"], chol_unb_stage_31["Median"], linestyle = "solid", color = "#3898EC", label = "Parallel Unblocked Cholesky")
plt.plot(chol_blk_stage_31["no_of_threads"], chol_blk_stage_31["Median"], linestyle = "solid", color = "#F59E0B", label = "Parallel Blocked Cholesky")

x = [1,2,4,5]
plt.plot(x, x, linestyle = "--", color = "green", label ="Ideal Parallel Scaling")
plt.ylim(top = 5)

plt.axhline(1, linestyle = ":", color = "black", label = "1.0x baseline")

plt.fill_between(chol_unb_stage_31["no_of_threads"], (chol_unb_stage_31["Median"] - (chol_unb_stage_31["IQR"]/2.0)),(chol_unb_stage_31["Median"] + (chol_unb_stage_31["IQR"]/2.0)), color = "#3898EC", alpha = 0.15) 
plt.fill_between(chol_blk_stage_31["no_of_threads"], (chol_blk_stage_31["Median"] - (chol_blk_stage_31["IQR"]/2.0)),(chol_blk_stage_31["Median"] + (chol_blk_stage_31["IQR"]/2.0)), color = "#F59E0B", alpha = 0.15) 

plt.scatter(chol_unb_stage_3["no_of_threads"], chol_unb_stage_3["Speedup"], marker = "x", color = "#3898EC", alpha = 0.35)
plt.scatter(chol_blk_stage_3["no_of_threads"], chol_blk_stage_3["Speedup"], marker = "x", color = "#F59E0B", alpha = 0.45)
plt.title("Comparison of the speedup of Cholesky algorithm\n w.r.t to the number of available threads")
plt.xlabel("Number of threads used for computation")
plt.ylabel("Speedup wrt to duration of one thread")
plt.legend()
plt.savefig("Three_A_chart.png", dpi = 150, bbox_inches = "tight")
plt.show()

#Fig 3(b) LU

lu_unb_stage_3 = stage_3_final[stage_3_final["Type"] == "Parallel Unblocked LU"]
lu_blk_stage_3 = stage_3_final[stage_3_final["Type"] == "Parallel Blocked LU"]


lu_unb_stage_31 = stage_3_final[stage_3_final["Type"] == "Parallel Unblocked LU"].drop_duplicates(subset=["no_of_threads"]).sort_values("no_of_threads")
lu_blk_stage_31 = stage_3_final[stage_3_final["Type"] == "Parallel Blocked LU"].drop_duplicates(subset=["no_of_threads"]).sort_values("no_of_threads")

plt.plot(lu_unb_stage_31["no_of_threads"], lu_unb_stage_31["Median"], linestyle = "solid", color = "#7C3AED", label = "Parallel Unblocked LU")
plt.plot(lu_blk_stage_31["no_of_threads"], lu_blk_stage_31["Median"], linestyle = "solid", color = "#10B981", label = "Parallel Blocked LU")

x = [1,2,4,5]
plt.plot(x, x, linestyle = "--", color = "green", label ="Ideal Parallel Scaling")
plt.ylim(top = 5)

plt.axhline(1, linestyle = ":", color = "black", label = "1.0x baseline")

plt.fill_between(lu_unb_stage_31["no_of_threads"], (lu_unb_stage_31["Median"] - (lu_unb_stage_31["IQR"]/2.0)),(lu_unb_stage_31["Median"] + (lu_unb_stage_31["IQR"]/2.0)), color = "#7C3AED", alpha = 0.15) 
plt.fill_between(lu_blk_stage_31["no_of_threads"], (lu_blk_stage_31["Median"] - (lu_blk_stage_31["IQR"]/2.0)),(lu_blk_stage_31["Median"] + (lu_blk_stage_31["IQR"]/2.0)), color = "#10B981", alpha = 0.15) 

plt.scatter(lu_unb_stage_3["no_of_threads"], lu_unb_stage_3["Speedup"], marker = "x", color = "#7C3AED", alpha = 0.35)
plt.scatter(lu_blk_stage_3["no_of_threads"], lu_blk_stage_3["Speedup"], marker = "x", color = "#10B981", alpha = 0.45)
plt.title("Comparison of the speedup of LU algorithm\n w.r.t to the number of available threads")
plt.xlabel("Number of threads used for computation")
plt.ylabel("Speedup wrt to duration of one thread")
plt.legend()
plt.savefig("Three_B_chart.png", dpi = 150, bbox_inches = "tight")
plt.show()
#Fig 4(a)
lu_blk_stage_4 = stage_4_final[stage_4_final["Type"] == "Parallel Blocked LU"]
LAPACK_stage_4 = stage_4_final[stage_4_final["Type"] == "LAPACK LU Method"]

lu_blk = lu_blk_stage_4.drop_duplicates("Bins").sort_values("Bins")
LAPACK_st_4 = LAPACK_stage_4.drop_duplicates("Bins").sort_values("Bins")

plt.plot(lu_blk["Bins"], lu_blk["Median"], linestyle = "solid", color = "blue", alpha = 1.0, label = "Parallel LU Method")
plt.plot(LAPACK_st_4["Bins"], LAPACK_st_4["Median"], linestyle = "solid", color = "orange", alpha = 1.0, label = "LAPACK LU Method")

plt.fill_between(lu_blk["Bins"], (lu_blk["Median"] - (lu_blk["IQR"]/2.0)), (lu_blk["Median"] + (lu_blk["IQR"]/2.0)), color = "blue", alpha = 0.15)
plt.fill_between(LAPACK_st_4["Bins"], (LAPACK_st_4["Median"] - (LAPACK_st_4["IQR"]/2.0)), (LAPACK_st_4["Median"] + (LAPACK_st_4["IQR"]/2.0)), color = "orange", alpha = 0.15)

plt.scatter(lu_blk_stage_4["Bins"], lu_blk_stage_4["Speedup"], marker = "x", color = "blue", alpha = 0.15)
plt.scatter(LAPACK_stage_4["Bins"], LAPACK_stage_4["Speedup"], marker = "x", color = "orange", alpha = 0.15)

plt.title("Comparison of LAPACK and LU Engine in C++")
plt.xlabel("Normalized Matrix Size Bin (N / N_base)")
plt.ylabel("Relative Speed vs. LAPACK (T_LAPACK / T_Ours)")
plt.legend()
plt.savefig("Four_A_chart.png", dpi = 150, bbox_inches = "tight")
plt.show()
#Fig 4(b)
ch_blk_stage_4 = stage_4_final[stage_4_final["Type"] == "Parallel Blocked Cholesky"]
LAPACK_stage_4 = stage_4_final[stage_4_final["Type"] == "LAPACK Cholesky Method"]

ch_blk = ch_blk_stage_4.drop_duplicates("Bins").sort_values("Bins")
LAPACK_st_4 = LAPACK_stage_4.drop_duplicates("Bins").sort_values("Bins")

plt.plot(ch_blk["Bins"], ch_blk["Median"], linestyle = "solid", color = "darkcyan", alpha = 1.0, label = "Parallel Cholesky Method")
plt.plot(LAPACK_st_4["Bins"], LAPACK_st_4["Median"], linestyle = "solid", color = "darkorange", alpha = 1.0, label = "LAPACK Cholesky Method")

plt.fill_between(ch_blk["Bins"], np.maximum(0,(ch_blk["Median"] - (ch_blk["IQR"]/2.0))), (ch_blk["Median"] + (ch_blk["IQR"]/2.0)), color = "darkcyan", alpha = 0.15)
plt.fill_between(LAPACK_st_4["Bins"], (LAPACK_st_4["Median"] - (LAPACK_st_4["IQR"]/2.0)), (LAPACK_st_4["Median"] + (LAPACK_st_4["IQR"]/2.0)), color = "darkorange", alpha = 0.15)

plt.scatter(ch_blk_stage_4["Bins"], ch_blk_stage_4["Speedup"], marker = "x", color = "darkcyan", alpha = 0.15)
plt.scatter(LAPACK_stage_4["Bins"], LAPACK_stage_4["Speedup"], marker = "x", color = "darkorange", alpha = 0.15)

plt.title("Comparison of LAPACK and Cholesky Engine in C++")
plt.xlabel("Normalized Matrix Size Bin (N / N_base)")
plt.ylabel("Relative Speed vs. LAPACK (T_LAPACK / T_Ours)")
plt.legend()
plt.savefig("Four_B_chart.png", dpi = 150, bbox_inches = "tight")
plt.show()


#Gflops functions from preproccesing py:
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

#-----------------------Stage 1-----------------------------------------
stage_1_final_1 = stage_1_final
ser_lu = stage_1_final[stage_1_final["Type"] == "Serial LU"]
pub_lu = stage_1_final[stage_1_final["Type"] == "Parallel Unblocked LU"]
pb_lu = stage_1_final[stage_1_final["Type"] == "Parallel Blocked LU"]
pb_lu = pb_lu[pb_lu["block_size"] == 64]

ser_chol = stage_1_final[stage_1_final["Type"] == "Serial Cholesky"]
pub_chol = stage_1_final[stage_1_final["Type"] == "Parallel Unblocked Cholesky"]
pb_chol = stage_1_final[stage_1_final["Type"] == "Parallel Blocked Cholesky"]
pb_chol = pb_chol[pb_chol["block_size"] == 256]

#sorting
gflops_ser_lu = sorted(list(ser_lu["GFLOPS"]))
gflops_pub_lu = sorted(list(pub_lu["GFLOPS"]))
gflops_pb_lu = sorted(list(pb_lu["GFLOPS"]))

gflops_ser_ch = sorted(list(ser_chol["GFLOPS"]))
gflops_pub_ch = sorted(list(pub_chol["GFLOPS"]))
gflops_pb_ch = sorted(list(pb_chol["GFLOPS"]))

#median
med_ser_lu = median_calculator(gflops_ser_lu)
med_pub_lu = median_calculator(gflops_pub_lu)
med_pb_lu = median_calculator(gflops_pb_lu)

med_ser_ch = median_calculator(gflops_ser_ch)
med_pub_ch = median_calculator(gflops_pub_ch)
med_pb_ch = median_calculator(gflops_pb_ch)

#IQR
IQR_ser_lu = IQR(gflops_ser_lu)
IQR_pub_lu = IQR(gflops_pub_lu)
IQR_pb_lu = IQR(gflops_pb_lu)

IQR_ser_ch = IQR(gflops_ser_ch)
IQR_pub_ch = IQR(gflops_pub_ch)
IQR_pb_ch = IQR(gflops_pb_ch)

#MAX
max_ser_lu = max(gflops_ser_lu)
max_pub_lu = max(gflops_pub_lu)
max_pb_lu = max(gflops_pb_lu)

max_ser_ch = max(gflops_ser_ch)
max_pub_ch = max(gflops_pub_ch)
max_pb_ch = max(gflops_pb_ch)

print("-------------------------------------Stage 1----------------------------------------------")
print("------------------------------------LU Decomposition------------------------------------")
print(f"Series LU            | median: {med_ser_lu} | IQR: {IQR_ser_lu} | max: {max_ser_lu}")
print(f"Parallel Unblocked LU  | median: {med_pub_lu} | IQR: {IQR_pub_lu} | max: {max_pub_lu}")
print(f"Parallel Blocked LU| median: {med_pb_lu} | IQR: {IQR_pb_lu} | max: {max_pb_lu}")

print("------------------------------Cholesky Decomposition------------------------------------")
print(f"Series Cholesky      | median: {med_ser_ch} | IQR: {IQR_ser_ch} | max: {max_ser_ch}")
print(f"Parallel Unblocked Cholesky| median: {med_pub_ch} | IQR: {IQR_pub_ch} | max: {max_pub_ch}")
print(f"Parallel Blocked Cholesky| median: {med_pb_ch} | IQR: {IQR_pb_ch} | max: {max_pb_ch}")
stage_1_final = stage_1_final_1
#--------------------------------Stage 2------------------------------------------

stage_2_final_1 = stage_2_final
print(stage_2_final_1.sort_values("GFLOPS", ascending = False)[["Type","Matrix_Size","Bins", "GFLOPS"]].drop_duplicates("Type"))

ser_lu = stage_2_final[(stage_2_final["Type"] == "Serial LU") & (stage_2_final["Bins"] == 571.0)]
pub_lu = stage_2_final[(stage_2_final["Type"] == "Parallel Unblocked LU")& (stage_2_final["Bins"] == 1595.0)]
pb_lu = stage_2_final[(stage_2_final["Type"] == "Parallel Blocked LU") & (stage_2_final["Bins"] == 1851.0)]


ser_chol = stage_2_final[(stage_2_final["Type"] == "Serial Cholesky")  & (stage_2_final["Bins"] == 315.0)]
pub_chol = stage_2_final[(stage_2_final["Type"] == "Parallel Unblocked Cholesky")& (stage_2_final["Bins"] == 4155.0)]
pb_chol = stage_2_final[(stage_2_final["Type"] == "Parallel Blocked Cholesky")& (stage_2_final["Bins"] == 2107.0)]


#sorting
gflops_ser_lu = sorted(list(ser_lu["GFLOPS"]))
gflops_pub_lu = sorted(list(pub_lu["GFLOPS"]))
gflops_pb_lu = sorted(list(pb_lu["GFLOPS"]))

gflops_ser_ch = sorted(list(ser_chol["GFLOPS"]))
gflops_pub_ch = sorted(list(pub_chol["GFLOPS"]))
gflops_pb_ch = sorted(list(pb_chol["GFLOPS"]))

#median
med_ser_lu = median_calculator(gflops_ser_lu)
med_pub_lu = median_calculator(gflops_pub_lu)
med_pb_lu = median_calculator(gflops_pb_lu)

med_ser_ch = median_calculator(gflops_ser_ch)
med_pub_ch = median_calculator(gflops_pub_ch)
med_pb_ch = median_calculator(gflops_pb_ch)

#IQR
IQR_ser_lu = IQR(gflops_ser_lu)
IQR_pub_lu = IQR(gflops_pub_lu)
IQR_pb_lu = IQR(gflops_pb_lu)

IQR_ser_ch = IQR(gflops_ser_ch)
IQR_pub_ch = IQR(gflops_pub_ch)
IQR_pb_ch = IQR(gflops_pb_ch)

#MAX
max_ser_lu = max(gflops_ser_lu)
max_pub_lu = max(gflops_pub_lu)
max_pb_lu = max(gflops_pb_lu)

max_ser_ch = max(gflops_ser_ch)
max_pub_ch = max(gflops_pub_ch)
max_pb_ch = max(gflops_pb_ch)

print("-------------------------------------Stage 2----------------------------------------------")
print("------------------------------------LU Decomosition------------------------------------")
print(f"Series LU            | median: {med_ser_lu} | IQR: {IQR_ser_lu} | max: {max_ser_lu}")
print(f"Parallel Unblocked LU  | median: {med_pub_lu} | IQR: {IQR_pub_lu} | max: {max_pub_lu}")
print(f"Parallel Blocked LU| median: {med_pb_lu} | IQR: {IQR_pb_lu} | max: {max_pb_lu}")

print("------------------------------Cholesky Decomposition------------------------------------")
print(f"Series Cholesky      | median: {med_ser_ch} | IQR: {IQR_ser_ch} | max: {max_ser_ch}")
print(f"Parallel Unblocked Cholesky| median: {med_pub_ch} | IQR: {IQR_pub_ch} | max: {max_pub_ch}")
print(f"Parallel Blocked Cholesky| median: {med_pb_ch} | IQR: {IQR_pb_ch} | max: {max_pb_ch}")

#--------------------------------Stage 3------------------------------------------

stage_3_final_1 = stage_3_final
print(stage_3_final_1.sort_values("GFLOPS", ascending = False)[["Type","no_of_threads","GFLOPS"]].drop_duplicates("Type"))

ser_lu = stage_3_final[(stage_3_final["Type"] == "Serial LU") & (stage_3_final["no_of_threads"] == 1.0)]
pub_lu = stage_3_final[(stage_3_final["Type"] == "Parallel Unblocked LU")& (stage_3_final["no_of_threads"] == 12.0)]
pb_lu = stage_3_final[(stage_3_final["Type"] == "Parallel Blocked LU") & (stage_3_final["no_of_threads"] == 16.0)]


ser_chol = stage_3_final[(stage_3_final["Type"] == "Serial Cholesky")  & (stage_3_final["no_of_threads"] == 1.0)]
pub_chol = stage_3_final[(stage_3_final["Type"] == "Parallel Unblocked Cholesky")& (stage_3_final["no_of_threads"] == 1.0)]
pb_chol = stage_3_final[(stage_3_final["Type"] == "Parallel Blocked Cholesky")& (stage_3_final["no_of_threads"] == 16.0)]


#sorting
gflops_ser_lu = sorted(list(ser_lu["GFLOPS"]))
gflops_pub_lu = sorted(list(pub_lu["GFLOPS"]))
gflops_pb_lu = sorted(list(pb_lu["GFLOPS"]))

gflops_ser_ch = sorted(list(ser_chol["GFLOPS"]))
gflops_pub_ch = sorted(list(pub_chol["GFLOPS"]))
gflops_pb_ch = sorted(list(pb_chol["GFLOPS"]))

#median
med_ser_lu = median_calculator(gflops_ser_lu)
med_pub_lu = median_calculator(gflops_pub_lu)
med_pb_lu = median_calculator(gflops_pb_lu)

med_ser_ch = median_calculator(gflops_ser_ch)
med_pub_ch = median_calculator(gflops_pub_ch)
med_pb_ch = median_calculator(gflops_pb_ch)

#IQR
IQR_ser_lu = IQR(gflops_ser_lu)
IQR_pub_lu = IQR(gflops_pub_lu)
IQR_pb_lu = IQR(gflops_pb_lu)

IQR_ser_ch = IQR(gflops_ser_ch)
IQR_pub_ch = IQR(gflops_pub_ch)
IQR_pb_ch = IQR(gflops_pb_ch)

#MAX
max_ser_lu = max(gflops_ser_lu)
max_pub_lu = max(gflops_pub_lu)
max_pb_lu = max(gflops_pb_lu)

max_ser_ch = max(gflops_ser_ch)
max_pub_ch = max(gflops_pub_ch)
max_pb_ch = max(gflops_pb_ch)

print("-------------------------------------Stage 3----------------------------------------------")
print("------------------------------------LU Decomosition------------------------------------")
print(f"Series LU            | median: {med_ser_lu} | IQR: {IQR_ser_lu} | max: {max_ser_lu}")
print(f"Parallel Unblocked LU  | median: {med_pub_lu} | IQR: {IQR_pub_lu} | max: {max_pub_lu}")
print(f"Parallel Blocked LU| median: {med_pb_lu} | IQR: {IQR_pb_lu} | max: {max_pb_lu}")

print("------------------------------Cholesky Decomposition------------------------------------")
print(f"Series Cholesky      | median: {med_ser_ch} | IQR: {IQR_ser_ch} | max: {max_ser_ch}")
print(f"Parallel Unblocked Cholesky| median: {med_pub_ch} | IQR: {IQR_pub_ch} | max: {max_pub_ch}")
print(f"Parallel Blocked Cholesky| median: {med_pb_ch} | IQR: {IQR_pb_ch} | max: {max_pb_ch}")

#--------------------------------Stage 4------------------------------------------

stage_4_final_1 = stage_4_final
print(stage_4_final_1.sort_values("GFLOPS", ascending = False)[["Type","Bins","Matrix_Size", "GFLOPS"]].drop_duplicates("Type"))

ser_lu = stage_4_final[(stage_4_final["Type"] == "Parallel Blocked LU") & (stage_4_final["Bins"] == 0.925)]
pub_lu = stage_4_final[(stage_4_final["Type"] == "LAPACK LU Method")& (stage_4_final["Bins"] == 0.925)]


ser_chol = stage_4_final[(stage_4_final["Type"] == "Parallel Blocked Cholesky")  & (stage_4_final["Bins"] == 1.075)]
pub_chol = stage_4_final[(stage_4_final["Type"] == "LAPACK Cholesky Method")& (stage_4_final["Bins"] == 1.150)]

#sorting
gflops_ser_lu = sorted(list(ser_lu["GFLOPS"]))
gflops_pub_lu = sorted(list(pub_lu["GFLOPS"]))

gflops_ser_ch = sorted(list(ser_chol["GFLOPS"]))
gflops_pub_ch = sorted(list(pub_chol["GFLOPS"]))

#median
med_ser_lu = median_calculator(gflops_ser_lu)
med_pub_lu = median_calculator(gflops_pub_lu)

med_ser_ch = median_calculator(gflops_ser_ch)
med_pub_ch = median_calculator(gflops_pub_ch)

#IQR
IQR_ser_lu = IQR(gflops_ser_lu)
IQR_pub_lu = IQR(gflops_pub_lu)

IQR_ser_ch = IQR(gflops_ser_ch)
IQR_pub_ch = IQR(gflops_pub_ch)

#MAX
max_ser_lu = max(gflops_ser_lu)
max_pub_lu = max(gflops_pub_lu)

max_ser_ch = max(gflops_ser_ch)
max_pub_ch = max(gflops_pub_ch)

print("-------------------------------------Stage 4----------------------------------------------")
print("------------------------------------LU Decomosition------------------------------------")
print(f"Parallel Blocked LU            | median: {med_ser_lu} | IQR: {IQR_ser_lu} | max: {max_ser_lu}")
print(f"LAPACK LU Method  | median: {med_pub_lu} | IQR: {IQR_pub_lu} | max: {max_pub_lu}")


print("------------------------------Cholesky Decomposition------------------------------------")
print(f"Parallel Blocked Cholesky      | median: {med_ser_ch} | IQR: {IQR_ser_ch} | max: {max_ser_ch}")
print(f"LAPACK Cholesky Method| median: {med_pub_ch} | IQR: {IQR_pub_ch} | max: {max_pub_ch}")

