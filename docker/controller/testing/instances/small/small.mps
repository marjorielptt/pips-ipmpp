* SCIP STATISTICS
*   Problem name     : test.lp
*   Variables        : 8 (0 binary, 0 integer, 0 implicit integer, 8 continuous)
*   Constraints      : 9
NAME          test.lp
OBJSENSE
  MIN
ROWS
 N  Obj 
 G  c1 
 L  c2 
 L  c3 
 G  c4 
 G  c5 
 L  c6 
 L  c7 
 G  c8 
 G  c9 
COLUMNS
    x1        Obj                              1  c6                               1 
    x1        c5                               1  c1                               1 
    x1        c9                               1  c7                               1 
    x1        c2                               1 
    x2        Obj                              1  c9                               1 
    x2        c1                               1  c2                               1 
    x2        c3                               1 
    x3        Obj                              1  c4                               1 
    x3        c3                               1 
    x4        c3                               1  c2                               1 
    x4        c4                               1  Obj                              1 
    x5        Obj                              1  c9                               1 
    x5        c8                               1  c5                               1 
    x5        c7                               1 
    x6        Obj                              1  c6                               1 
    x7        c6                               1  Obj                              1 
    x8        c8                               1  Obj                              1 
    x8        c7                               1 
RHS
    RHS       c1                               1  c2                               2 
    RHS       c3                               2  c4                               1 
    RHS       c5                               1  c6                               2 
    RHS       c7                               3  c8                               1 
    RHS       c9                               2 
BOUNDS
 PL Bound     x1                                 
 PL Bound     x2                                 
 PL Bound     x3                                 
 PL Bound     x4                                 
 PL Bound     x5                                 
 PL Bound     x6                                 
 PL Bound     x7                                 
 PL Bound     x8                                 
ENDATA