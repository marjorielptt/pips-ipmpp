Set i rows    / i1*i6 /
    j columns / j1*j6 /;

parameter g(j) obj coefficients / j1 1, j2 -1, j3 1, j4 -1, j5 1, j6 -1 /
          b(i) right hand side  / i1 2, i2 4, i3 1, i4 1, i5 1, i6 6 /

Table A(i,j)
    j1    j2    j3    j4    j5    j6
i1   2
i2         4
i3               1
i4                     1
i5                           1
i6   1     1     1     1     1     1
;
*    1     1     1     1     1     1
* fully determined variables:


Variables          x(j)
Variable           z      objective variable
Equations          e(i)   equality equations
                   defobj objective function;

defobj.. z =e= sum(j, g(j)*x(j));
e(i)..   sum(j, A(i,j)*x(j)) =e= b(i);

Model m /all/ ;

$ifthen %METHOD%==PIPS
*annotations for variables:
  x.stage('j3') = 2;
  x.stage('j4') = 2;
  x.stage('j5') = 3;
  x.stage('j6') = 3;
*annotations for equations:
  e.stage('i1') = 1;
  e.stage('i2') = 1;
  e.stage('i3') = 2;
  e.stage('i4') = 2;
  e.stage('i5') = 3;
  e.stage('i6') = 4;
  defobj.stage  = 4;

*For creation of gdx files:
$ echo jacobian test_solved_in_presolve.gdx > convertd.opt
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
