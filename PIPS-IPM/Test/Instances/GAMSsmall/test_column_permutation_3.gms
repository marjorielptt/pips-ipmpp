Set i rows    / i1*i14 /
    j columns / j1*j14 /;

parameter g(j) obj coefficients / j1 1, j2 1, j3 1, j4 1, j5 1, j6 1, j7 1, j8 1, j9 1, j10 1, j11 1, j12 1, j13 1, j14 1 /
          bA(i) right hand side  / i1 1, i2 -2, i3 0, i4 1, i5 -2, i6 0, i7 1, i8 -2, i9 0, i10 1, i11 -2, i12 0, i13 -4, i14 -5 /
          cupp(i) c right hand side   / i1 1, i2 -1, i3 100, i4 100, i5 100, i6 100, i7 100, i8 100, i9 100, i10 1, i11 0, i12 0, i13 100, i14 100 /

* Move columns j1 to node 1 behind j8, j3 to node 3 behind j13, and j6 to node 2 behind j11.
* Move columns j9 from node 1 to node 0. Move column j14 from node 3 to node 0.

Table A(i,j)
    j1    j2    j3    j4    j5    j6    j7    j8    j9   j10   j11   j12   j13   j14
i1         3           2    -1
i2         2          -2     4
i3        -1         0.5    -1
i4   3                                   2    -1
i5   2                                  -2     4
i6  -1                                 0.5    -1
i7                                 2                       3    -1
i8                                -2                       2     4
i9                               0.5                      -1    -1
i10             -1                                                     3     2
i11              4                                                     2    -2
i12             -1                                                    -1   0.5
i13  1     1     1     1     1     1     1     1     3     1     1     1
i14  1     1     1     1     1     1     1     1     1     1     1     1           3
;
*    1     1    -2    -2    -2    -2    -2    -2     2     1    -2     1    -2     1
* expected values for x full determined by Ax=b

Table C(i,j)
    j1    j2    j3    j4    j5    j6    j7    j8    j9   j10   j11   j12   j13   j14
i1         1
i2         1           1
i3                           1
i4   1                                   1
i5                                       1     1
i6   1                                   1     1
i7                                 1                       1
i8                                 1
i9                                 1                             1
i10        1                                               1
i11                                                                          1
i12              1
i13        1     1     1                             1           1           1    -1
i14        1                                   1     1                       1    -1
;

Variables          x(j) / j1.lo -5 /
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
  x.stage('j7') = 2;
  x.stage('j8') = 2;
  x.stage('j9') = 2;
  x.stage('j10') = 3;
  x.stage('j11') = 3;
  x.stage('j12') = 4;
  x.stage('j13') = 4;
  x.stage('j14') = 4;
*annotations for equations:
  e.stage('i1') = 1;
  e.stage('i2') = 1;
  e.stage('i3') = 1;
  e.stage('i4') = 2;
  e.stage('i5') = 2;
  e.stage('i6') = 2;
  e.stage('i7') = 3;
  e.stage('i8') = 3;
  e.stage('i9') = 3;
  e.stage('i10') = 4;
  e.stage('i11') = 4;
  e.stage('i12') = 4;
  e.stage('i13') = 5;
  e.stage('i14') = 5;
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
  le.stage('i12') = 4;
  le.stage('i13') = 5;
  le.stage('i14') = 5;
  defobj.stage  = 5;


*For creation of gdx files:
$ echo jacobian test_column_permutation_3.gdx > convertd.opt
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
