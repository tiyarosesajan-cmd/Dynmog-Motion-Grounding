#!/usr/bin/env python3
# ==============================================================================
# DynMoG: Dynamic Motion Grounding (DATA404 Final Submission, AY 2026)
# Component: Referent Extractor (Semantic "WHAT" Target Parsing)
# 
# Purpose:
#   Extracts primary target referents, action modifiers, and candidate referring
#   expressions from complex natural language video reasoning queries.
#   Used to guide spatial localization when questions describe actors indirectly.
# ==============================================================================

# ------------------------------------------------------------------------------
# BLOCK 1: Standard Regular Expression and Typing Imports
# ------------------------------------------------------------------------------
# Import re for regex parsing, prefix stripping, and token pattern matching
import re

# Import typing primitives for clear function signatures
from typing import List, Dict, Optional, Any


# ------------------------------------------------------------------------------
# BLOCK 2: ReferentExtractor Class Definition and Rule Initializations
# ------------------------------------------------------------------------------
class ReferentExtractor:
    """
    Rule-based semantic parser that decomposes interrogative sentences into
    grammatical subject referents, action verb phrases, and candidate bounding tags.
    """

    def __init__(self):
        # Compiled list of interrogative wh-question prefixes to be stripped
        self.question_prefixes = [
            r"^why\s+did\s+(the\s+)?",
            r"^what\s+(is|are|was|were|did)\s+(the\s+)?",
            r"^who\s+(is|are|was|were|did)\s+(the\s+)?",
            r"^where\s+(is|are|was|were|did)\s+(the\s+)?",
            r"^how\s+did\s+(the\s+)?",
            r"^which\s+(object|person|animal|item)\s+(is|was)\s+",
        ]

    # --------------------------------------------------------------------------
    # BLOCK 3: Primary Referent and Action Candidate Extraction Method
    # --------------------------------------------------------------------------
    def extract_referents(
        self,
        question: str,                             # Natural language reasoning query
        predicted_answer: Optional[str] = None,    # Optional language model predicted answer string
        custom_target: Optional[str] = None       # Optional user-specified manual target override
    ) -> Dict[str, Any]:
        """
        Parses question and answer to extract primary actor and action modifier phrases.
        Returns:
            Dictionary containing 'primary_referent', 'action_referent', and 'all_candidates'
        """
        # If user explicitly provides a custom target referent, honor it directly
        if custom_target and len(custom_target.strip()) > 0:
            return {
                "primary_referent": custom_target.strip(),
                "action_referent": custom_target.strip(),
                "all_candidates": [custom_target.strip()]
            }

        # Strip whitespace and trailing question mark from query
        cleaned_q = question.strip().rstrip("?").strip()
        
        # ----------------------------------------------------------------------
        # Sub-Block 3A: Identify Grammatical Subject Actor via Verb Boundary Splitting
        # ----------------------------------------------------------------------
        subject = None

        # Iterate over question prefix patterns
        for pattern in self.question_prefixes:
            # Check for pattern match at the start of the query
            m = re.search(pattern, cleaned_q, re.IGNORECASE)
            if m:
                # Extract remainder of query after stripping the interrogative prefix
                remainder = cleaned_q[m.end():]

                # Split remainder before common active action verbs
                verb_splits = re.split(
                    r"\s+(put|do|did|doing|wear|wearing|hold|holding|run|running|jump|jumping|look|looking|stare|staring|break|breaking|ski|skiing|sit|sitting|stand|standing|walk|walking|touch|touching|throw|throwing|catch|catching|push|pushing)\b",
                    remainder,
                    flags=re.IGNORECASE
                )

                # If verb split succeeded, the noun phrase before the verb is our target subject
                if len(verb_splits) > 1:
                    subject = verb_splits[0].strip()
                break

        # Fallback heuristic: search for noun phrases following the definite article 'the'
        if not subject:
            the_match = re.search(r"\bthe\s+([a-zA-Z0-9_\-\s]+)", cleaned_q, re.IGNORECASE)
            if the_match:
                words = the_match.group(1).split()
                # Take first 2 words after 'the'
                subject = " ".join(words[:2])
            else:
                # Ultimate generic fallback subject
                subject = "person"

        # Clean leading determiners ('the', 'a', 'an') from subject string
        subject = re.sub(r"^(the|a|an)\s+", "", subject, flags=re.IGNORECASE).strip()

        # ----------------------------------------------------------------------
        # Sub-Block 3B: Extract Secondary Action and Object Modifiers
        # ----------------------------------------------------------------------
        # Initialize list of candidate referent queries with the base subject
        candidates = [subject]
        
        # Check for specific anatomical body parts or physical objects mentioned in query
        body_parts = ["hands", "eyes", "face", "head", "feet", "arms", "legs"]
        for bp in body_parts:
            if re.search(rf"\b{bp}\b", cleaned_q, re.IGNORECASE):
                # Add compound referent (e.g. 'two ladies hands')
                candidates.append(f"{subject} {bp}")
                # Add bare anatomical referent (e.g. 'hands')
                candidates.append(bp)

        # Contextual check for combined spatial gestures (e.g. hand shielding eyes)
        if "eyes" in cleaned_q.lower() and "hands" in cleaned_q.lower():
            candidates.insert(1, "hands above eyes")

        # Incorporate concise predicted answer string if available and informative
        if predicted_answer:
            cleaned_ans = predicted_answer.strip().rstrip(".").strip()
            # If answer is non-empty and contains at most 4 words
            if len(cleaned_ans) > 0 and len(cleaned_ans.split()) <= 4:
                candidates.append(cleaned_ans)

        # De-duplicate candidate queries while preserving priority ordering
        unique_candidates = []
        for c in candidates:
            if c not in unique_candidates and len(c.strip()) > 0:
                unique_candidates.append(c.strip())

        # Return structured referents dictionary
        return {
            "primary_referent": unique_candidates[0],
            "action_referent": unique_candidates[1] if len(unique_candidates) > 1 else unique_candidates[0],
            "all_candidates": unique_candidates
        }


# ------------------------------------------------------------------------------
# BLOCK 4: Self-Testing Execution Routine
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    # Instantiate extractor
    extractor = ReferentExtractor()

    # Define test query
    test_q = "Why did the two ladies put their hands above their eyes while staring out?"

    # Define mock answer
    test_ans = "to see better"

    # Run extraction
    res = extractor.extract_referents(test_q, test_ans)

    # Print results
    print("Referent Extraction Test:")
    print("Question:", test_q)
    print("Answer:", test_ans)
    print("Extracted:", res)
