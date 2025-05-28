Set i rows    / i1*i16 /
* subset of linking rows
    j columns / j1*j15 /;

* Add a few ge constraints
Set ige(i) / i12, i13, i15 /;
Set ile(i) subset of rows with LE constraints / i1*i11, i14, i16 /;

parameter g(j) obj coefficients / j1 1, j2 1, j3 1, j4 1, j5 -1, j6 -1, j7 1, j8 1, j9 1, j10 1, j11 1, j12 1, j13 1, j14 1, j15 1 /
          bA(i) right hand side  / i1 0, i2 1, i3 -2, i4 0, i5 -2, i6 0, i7 1, i8 -3, i9 -2, i10 1, i11 1, i12 -4, i13 -4, i14 -2, i15 0, i16 0 /
          cupp(i) c right hand side   / i1 4, i2 100, i3 100, i4 0, i5 100, i6 100, i7 3, i8 100, i9 100, i10 100, i11 2, i14 100, i16 100 /
          clow(i) / i12 1, i13 -5, i15 0 /

* This example is the similar to _5, but all columns are moved to the linking variables block (j4 stays the same, j8 becomes j5 and j15 becomes j6).

* j4 is pushing downwards and the only down-lock apart from its bound is i4.
* We have (j1 + j7 - cupp(i4)) / 4 <= j4 and max{j1 + j7 - cupp(i4)} / 4 = (2 + 2 - 0) / 4 = 1 -> j4 <= 1 is a valid upper dual tightening

* j5 is pushing upwards and we have 2 up-locks, i7 and i11.
*   i7: j5 <= 3 - (1 * j1 + 2 * j2 + 2 * j10 + 3 * j11 + 4 * j12) -> 3 - max (j1 + 2 * j2 + 2 * j10 + 3 * j11 + 4 * j12) = 3 - (2 + 2 * -2 + 2 * 2 + 3 * 0 + 4 * 0)
*                                                                                                                        = 3 - (2) = 1
*  i11: j5 <= (2 - (-j2 + j10 - 0.5 j11 + j12)) / 2 -> 1 - max(-j2 + j10 - 0.5 j11 + j12) / 2 = 1 - (-1 * -4 + 2 + -0.5 * -4 + 0) / 2 = 1 - (2) = -3
* -> -3 is a valid lower dual bound for j5

* Not that initially, j4 has no upper bound - we need 2 rounds of linking variable dual tightening to find the next reduction:
*
* j6 is pushing upwards, we have 2 up-locking rows, i12 and i15, and three down locking rows i13, i14, and i16.
*  i12: j6 <= j15 - 1 -> -2 -1 = -3
*
*  i15: 4 * j6 <= 0.5 j1 + 0.25 j2 - 2 j4 + j8 - j12 - 0 -> min(0.5 j1 + 0.25 j2 - 2 j4 + j8 - j12) / 4 = (-1 -1 -2 -4 + 0) / 4 = -2
*-> -3 is a valid lower dual bound for j6

Table A(i,j)
    j1    j2    j3    j4    j5    j6    j7    j8    j9   j10   j11   j12   j13   j14   j15
i1  -1   0.5    -1
i2   3     2    -1
i3   2    -2     4
i4   1     1                             3     2    -1
i5                                       2    -2     4
i6                                      -1   0.5    -1
i7                                                         3     2    -1
i8   1           1                                         2    -2     4
i9         1                                              -1   0.5    -1
i10                                                                          3     2    -1
i11  1    -1                                                                 2    -2     4
i12        1     1                                                          -1   0.5    -1
i13                                      1     1     1     1     1
i14  1     1                                   1                             1
i15
i16
;
*    1    -2    -2     ?     ?     ?    -2    -2     1    -2    -2     1    -2    -2     1
* expected values for x

Table C(i,j)
       j1    j2    j3    j4    j5    j6    j7    j8    j9   j10   j11   j12   j13   j14   j15
i1      2    -1     2
i2            1
i3     -4           1
i4      1                -4                 1
i5            1     1     1                       1
i6                                                      1
i7      1     2                 1                             2     3     4
i8      1     1     1          -2                                   1
i9                           -0.5                          -0.5  -0.5
i10  0.25        0.25         -13                           0.5  -0.5     1
i11          -1                 2                             1  -0.5     1
i12                                  -1                                                     1
i13                                   1                                               1
i14                                  -1                                                     1
i15   0.5  0.25          -2          -4           1                      -1
i16     1                 1  -100    -1           1                 1
;

Variables          x(j) / j1.lo -2, j1.up 2, j2.lo -4, j2.up -2, j3.up 0, j4.lo -2, j7.up 2, j8.lo -4, j9.up 10, j10.up 2, j11.lo -4, j11.up 0, j12.up 0, j15.lo -2 /
Variable           z      objective variable
Equations          e(i)   equality equations
                   ge(i)  greater than inequality equations
                   le(i)  less than inequality equations
                   defobj objective function;

defobj.. z =e= sum(j, g(j)*x(j));
e(i)..   sum(j, A(i,j)*x(j)) =e= bA(i);
le(ile(i))..  sum(j, C(i,j)*x(j)) =l= cupp(i);
ge(ige(i))..  sum(j, C(i,j)*x(j)) =g= clow(i);

Model m /all/ ;

$ifthen %METHOD%==PIPS
*annotations for variables:
  x.stage('j7') = 2;
  x.stage('j8') = 2;
  x.stage('j9') = 2;
  x.stage('j10') = 3;
  x.stage('j11') = 3;
  x.stage('j12') = 3;
  x.stage('j13') = 4;
  x.stage('j14') = 4;
  x.stage('j15') = 4;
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
  le.stage('i10') = 3;
  le.stage('i11') = 3;
  ge.stage('i12') = 4;
  ge.stage('i13') = 4;
  le.stage('i14') = 4;
  ge.stage('i15') = 5;
  le.stage('i16') = 5;
  defobj.stage  = 5;


*For creation of gdx files:
$ echo jacobian test_dual_tightening_6.gdx > convertd.opt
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
