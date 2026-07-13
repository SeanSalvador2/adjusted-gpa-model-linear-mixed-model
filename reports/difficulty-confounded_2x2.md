# Difficulty report: confounded_2x2

**REFUSED — insufficient overlap to separate difficulty from cohort.**

No difficulty estimates or adjusted GPAs are emitted for this dataset.

```
identified: False
design-matrix rank: 2/3
course-term components: 2
  block course_vs_term: NOT identified
  block course_within_dept: NOT identified
  block term: NOT identified
  ! design matrix is rank-deficient: columns course[PHYS 102], term[T2] are aliased — 'hard course' and 'weak cohort' cannot be separated
  ! course-term component 0: courses=['PHYS 101'] terms=['T1']
  ! course-term component 1: courses=['PHYS 102'] terms=['T2']
  ! more than one course-term component: course-vs-term contrasts across components are not identified
  warn: course PHYS 101 observed in only one term (identified but fragile)
  warn: course PHYS 102 observed in only one term (identified but fragile)
  warn: term T1 contains only one course (identified but fragile)
  warn: term T2 contains only one course (identified but fragile)
```
