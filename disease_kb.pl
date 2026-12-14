
:- dynamic symptom/1.

% Rules: disease(Name, [Symptoms])
disease(flu, [fever, cough, sore_throat, headache, tiredness]).
disease(cold, [sneezing, cough, runny_nose, sore_throat]).
disease(covid19, [fever, cough, tiredness, loss_of_taste, shortness_of_breath]).
disease(malaria, [fever, chills, sweating, headache, nausea]).
disease(dengue, [fever, rash, joint_pain, headache, muscle_pain]).

% Match strength: count number of symptoms matched
match_score(Disease, Score) :-
    disease(Disease, Symptoms),
    findall(S, (symptom(S), member(S, Symptoms)), Matches),
    length(Matches, Score).

% Highest scoring disease
possible_disease(Disease) :-
    setof(Score-D, match_score(D, Score), Scores),
    reverse(Scores, [MaxScore-Disease | _]).
