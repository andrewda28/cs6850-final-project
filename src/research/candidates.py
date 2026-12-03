"""Prespecified candidate grids; no test labels or outcomes are consulted."""

from dataclasses import asdict

from src.research.selection import Candidate


def candidate_pool(family):
    specialists = ('medication', 'radiology', 'procedure', 'notes')
    single = [
        Candidate('single_original_0.5', 'identity', ('single_llm',), fixed_threshold=.5),
        Candidate('single_original_tuned', 'identity', ('single_llm',)),
        Candidate('single_candidate_0.5', 'identity', ('single_candidate',), fixed_threshold=.5),
        Candidate('single_candidate_tuned', 'identity', ('single_candidate',)),
        Candidate('single_sigmoid_calibration', 'platt', ('single_candidate',)),
        Candidate('evidence_only', 'identity', ('evidence_only',)),
        Candidate('notes_only', 'identity', ('notes_only',)),
        Candidate('diagnosis_only_llm', 'identity', ('diagnosis_only_llm',)),
    ]
    multi = [
        Candidate('multi_original_0.5', 'identity', ('multi_agent',), fixed_threshold=.5),
        Candidate('multi_original_tuned', 'identity', ('multi_agent',)),
        *[Candidate(f'original_specialist_{kind}', kind, tuple('original_' + s for s in specialists))
          for kind in ('weighted', 'max', 'logistic')],
        Candidate('specialist_mean', 'mean', specialists),
        Candidate('specialist_max', 'max', specialists),
        Candidate('specialist_weighted', 'weighted', specialists),
        *[Candidate(f'specialist_logistic_C{c}', 'logistic', specialists, regularization=c) for c in (.1, 1, 10)],
        Candidate('synthesizer', 'identity', ('synthesizer_candidate',)),
        *[Candidate(f'without_{removed}', 'mean', tuple(s for s in specialists if s != removed)) for removed in specialists],
    ]
    adaptive = [Candidate('adaptive_original', 'identity', ('adaptive_agent',), fixed_threshold=.5)]
    for lower, upper in ((.49,.51), (.45,.55), (.4,.6), (.3,.5), (.5,.7)):
        for chosen in (specialists, ('notes',), ('notes', 'radiology')):
            adaptive.append(Candidate(f'adaptive_{lower}_{upper}_{"_".join(chosen)}', 'adaptive',
                                      ('single_candidate', *chosen), band=(lower, upper)))
    groups = {'single': single, 'multi': multi, 'adaptive': adaptive, 'all': single + multi + adaptive}
    if family not in groups:
        raise ValueError('Unknown candidate family')
    return [asdict(candidate) for candidate in groups[family]]
