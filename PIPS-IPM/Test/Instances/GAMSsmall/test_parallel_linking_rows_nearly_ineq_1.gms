Set i rows    / i1*i11 /
* subset of linking rows
    j columns / j1*j9 /;

parameter g(j) obj coefficients / j1 0, j2 0, j3 0, j4 1, j5 1, j6 1, j7 1, j8 1, j9 1 /
          bA(i) right hand side  / i1 1, i2 -2, i3 0, i4 0, i5 -2, i6 0, i7 1.25, i8 -1 /
          cupp(i) c right hand side   / i1 100, i2 100, i3 200, i4 100, i5 100, i6 100, i7 100, i8 100, i9 100, i10 100, i11 200 /


* in this example the parallel row presolver should detect two parallel equality rows - one in B0 and one in B2 and delete them from the system
Table A(i,j)
    j1    j2    j3     j4    j5    j6    j7    j8    j9
i1   1                  3     2    -1
i2                      4    -2     4
i3                          0.5    -1
i4                                        3     2    -1
i5   1                                    2    -2     4
i6                                       -1          -1
i7                                  1     1           1
i8   1                  1                       1
;
*    0     1    -2    -2      1    -2    -2     1    -2    -2     1    -2    -2
* expected values for x full determined by Ax=b

Table C(i,j)
    j1    j2    j3     j4    j5    j6    j7    j8    j9
i1  -1
i2         1
i3               1
i4                      1
i5                            1
i6                                  1
i7                                        1
i8                                              1
i9                                                    1
i10        3            1     1                 1
i11              3      2     2                 2
;

Variables          x(j) / j4.lo -2000, j2.lo 0, j3.lo 0 /
Variable           z      objective variable
Equations          e(i)   equality equations
                   le(i)  less than inequality equations
                   defobj objective function;

defobj.. z =e= sum(j, g(j)*x(j));
e(i)..   sum(j, A(i,j)*x(j)) =e= bA(i);
le(i)..  sum(j, C(i,j)*x(j)) =l= cupp(i);

Model m /all/ ;


$ifthen %METHOD%==PIPS
*annotations for variables:
  x.stage('j4') = 2;
  x.stage('j5') = 2;
  x.stage('j6') = 2;
  x.stage('j7') = 3;
  x.stage('j8') = 3;
  x.stage('j9') = 3;
*annotations for equations:
  e.stage('i1') = 2;
  e.stage('i2') = 2;
  e.stage('i3') = 2;
  e.stage('i4') = 3;
  e.stage('i5') = 3;
  e.stage('i6') = 3;
  e.stage('i7') = 4;
  e.stage('i8') = 4;
  le.stage('i1') = 1;
  le.stage('i2') = 1;
  le.stage('i3') = 1;
  le.stage('i4') = 2;
  le.stage('i5') = 2;
  le.stage('i6') = 2;
  le.stage('i7') = 3;
  le.stage('i8') = 3;
  le.stage('i9') = 3;
  le.stage('i10') = 4;
  le.stage('i11') = 4;
  defobj.stage  = 4;


*For creation of gdx files:
$ echo jacobian test_parallel_linking_rows_nearly_ineq_1.gdx > convertd.opt
  option lp=convertd;
  m.optfile = 1;
  solve m use lp min z;
$else
  option lp=cplex;
$ onecho > cplex.opt
  lpmethod 4
  solutiontype 2
$ offecho
  m.optfile = 1;
  solve m use lp min z;
$endif
