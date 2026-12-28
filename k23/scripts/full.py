import os,sys
ns=os.environ['NSYS']
os.execv(ns,[ns,'profile','--trace=cuda,nvtx,osrt','--sample=none','--cpuctxsw=none',
    '--trace-fork-before-exec=true','--cuda-graph-trace=node','--capture-range=cudaProfilerApi',
    '--capture-range-end=repeat','-o',os.path.join(os.environ['OUT'],'window'),sys.executable,*sys.argv[1:]])
