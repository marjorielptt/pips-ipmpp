Set i(*) Equation names ;
Set j(*) Variable names ;
Scalar objcoef objective coefficient ;
Scalar objconst objective constant ;
Scalar objjacval objective jacobian value / 1 /;
Equation e(i) equations ;
Parameter A(i,j) jacobian ;

set testSym1(*), testSym2(*,*);
$onEchoV > isEmpty.gms
$loadR testSym%2=%1
$ifE card(testSym%2)>0 $abort Expect %1 to be empty
$offEcho

$if not set input_gdx $set input_gdx mps2gms_with_dec.gdx
$if not set output_gdx $set output_gdx mps2jac_with_dec

$gdxIn %input_gdx%
$load i
$load j

$batInclude isEmpty  ir  1
* $batInclude isEmpty  ik  1
$batInclude isEmpty  jb  1
$batInclude isEmpty  ji  1
$batInclude isEmpty  jsc 1
$batInclude isEmpty  jsi 1
$batInclude isEmpty  s   1
$batInclude isEmpty  js1 2
$batInclude isEmpty  js2 2

$onEmpty
Set jb(j) binary variables / /;
Set ji(j) integer variables / /;
Set jsc(j) semi-continuous variables / /;
Set jsi(j) semi-integer variables / /;
Set s(*) sos sets / /;
Set js1(s,j) sos1 variables / /;
Set js2(s,j) sos2 variables / /;
Set ANl(i,j) nonlinear jacobian indicator / /;

Variable x(j) variables / #j.lo 0 /;

$onMulti
set i / objequ /;
set j / objvar /;
$offMulti
Set jobj(j) objective variable / objvar / ;
Set iobj(i) 'objective row (if reformulation possible, empty otherwise)' / objequ / ;

Parameters
     c(j)      "objective coefficients"
     cobj      "objective constant"
     stagei(i) "decomposition equation block number"
     b(i)      "right hand sides";
Sets ig(i)     "greater-than-or equal rows"
     il(i)     "less-than-or equal rows";

$LoadM x=xc objcoef=objsense c objconst=cobj b A=ac ig il stagei

e.fx(i) = b(i);
e.lo(il) = -inf;
e.up(ig) = +inf;
e.scale(i) = stagei(i);

A('objequ',j) = c(j);
A('objequ','objvar') = -1;
e.fx('objequ') = objconst;

$setenv GDXCOMPRESS 1
execute_unload '%output_gdx%.gdx', i, j, jb, ji, jsc, jsi, s, js1, js2, jobj, iobj, objcoef, objconst, objjacval, e, x, A, ANl;
