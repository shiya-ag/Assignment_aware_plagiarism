Assignment-Aware Plagiarism Detection

Most plagiarism tools flag any pair of submissions with a high similarity score, so honest students who write similar code on short or standard problems get flagged too. This project reduces those false accusations. It checks each pair against the whole class, finds the code the pair shares, and removes simple code that most students wrote. It then recalculates similarity on what remains and uses AST cyclomatic complexity to judge how strong the remaining evidence is. A CodeBERT pair classifier fine-tuned on hard negatives (independent solutions to the same problem that look alike) supports the decision.

Scope: Python submissions.
Main metric: false-positive rate on honest look-alike solutions.
