% sharding_asp_encoding.lp
% This is the ASP encoding for minimum set cover of sharding rules.
%
% Input facts required:
%   query(q1).
%   rule(r1).
%   covers(r1,q1).
%   sem_rule(r1).
%   horiz_rule(r1).
%
% A rule is selected if it is in the solution set.
{ select(R) } :- rule(R).

% Require at least one semantic/by-class rule to be selected.
:- not 1 { select(R) : sem_rule(R) }.

% If a query is not covered by a selected horizontal rule, require at least two covers.
hcover(Q) :- select(R), covers(R,Q), horiz_rule(R).
:- query(Q), not hcover(Q), #count { R : select(R), covers(R,Q) } < 2.

% Every query must be covered by at least one selected rule. This means every query should be split.
covered(Q) :- select(R), covers(R,Q).
:- query(Q), not covered(Q).

% Forbid selecting rules that appear in all queries (to make splits more interesting). 
:- select(R), forbidden(R).

% Minimize the number of selected rules.
#minimize { 1,R : select(R) }.

% Show selected rules.
#show select/1.
