Set i rows    / i1*i19 /
* subset of linking rows
    j columns / j1*j12 /;

parameter g(j) obj coefficients / j1 1, j2 1, j3 1, j4 1, j5 1, j6 1, j7 1, j8 1, j9 1, j10 1, j11 1, j12 1 /
          bA(i) right hand side  / i1 1, i2 -2, i3 -1, i4 0, i5 0.5, i6 2, i7 -4, i8 -2, i9 -2, i10 2, i11 1, i12 -2, i13 0, i14 0, i15 0, i16 2, i17 -2, i18 -10, i19 -1 /

* Test simple linearly dependent rows in nodes -1, 1, and 2. Similar to test_lindep_1 but has entries in Ai matrices. All detected rows are fully redundant (also in Ai!)
* we have i3 = i1 + i2 + 2 i4 = -1
*         i5 = 0.5 i1 - 4 i4 = 0.5

* we have i9 = i6 + i7
*         i10 = i9 - 2 i8

* we have i17 = - i15 - i16

Table A(i,j)
    j1    j2    j3     j4    j5    j6    j7    j8    j9   j10   j11   j12
i1   3     2    -1
i2   2    -2     4
i3   3     1     1
i4  -1   0.5    -1
i5 5.5    -1   3.5
i6   1                  3     2    -1
i7         1            2    -2     4
i8               1     -1   0.5    -1
i9   1     1            5     0     3
i10  1     1    -2      7    -1     5
i11                                       3     2    -1
i12                                       2    -2     4
i13                                      -1   0.5    -1
i14 -1                                                      3     2    -1
i15       -1                                                2    -2     4
i16             -1                                         -1   0.5    -1
i17        1     1                                         -1   1.5    -3
i18  1     1     1      1     1     1     1     1           1     1     1
i19  1     1
;
*    1    -2    -2      1    -2    -2     1    -2    -2     1    -2    -2
* expected values for x full determined by Ax=b

Variables          x(j)
Variable           z      objective variable
Equations          e(i)   equality equations
                   defobj objective function;

defobj.. z =e= sum(j, g(j)*x(j));
e(i)..   sum(j, A(i,j)*x(j)) =e= bA(i);

Model m /all/ ;


$ifthen %METHOD%==PIPS
*annotations for variables:
  x.stage('j4') = 2;
  x.stage('j5') = 2;
  x.stage('j6') = 2;
  x.stage('j7') = 3;
  x.stage('j8') = 3;
  x.stage('j9') = 3;
  x.stage('j10') = 4;
  x.stage('j11') = 4;
  x.stage('j12') = 4;
*annotations for equations:
  e.stage('i1') = 1;
  e.stage('i2') = 1;
  e.stage('i3') = 1;
  e.stage('i4') = 1;
  e.stage('i5') = 1;
  e.stage('i6') = 2;
  e.stage('i7') = 2;
  e.stage('i8') = 2;
  e.stage('i9') = 2;
  e.stage('i10') = 2;
  e.stage('i11') = 3;
  e.stage('i12') = 3;
  e.stage('i13') = 3;
  e.stage('i14') = 4;
  e.stage('i15') = 4;
  e.stage('i16') = 4;
  e.stage('i17') = 4;
  e.stage('i18') = 5;
  e.stage('i19') = 5;
  defobj.stage  = 5;

*For creation of gdx files:
$ echo jacobian test_lindep_2.gdx > convertd.opt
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
