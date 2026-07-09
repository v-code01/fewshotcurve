from fewshot import (
    parse_gold, parse_pred, exemplar_solution, build_prompt, correct,
)


def test_parse_gold():
    assert parse_gold("work\n#### 72") == "72"
    assert parse_gold("x\n#### 1,000") == "1000"


def test_parse_pred():
    assert parse_pred("So the answer is 18.") == "18"
    assert parse_pred("no digits") is None


def test_exemplar_solution_strips_calc_and_ends_in_answer():
    ans = "He had 5 <<2+3=5>> apples then ate 2.\n#### 3"
    sol = exemplar_solution(ans)
    assert "<<" not in sol
    assert sol.endswith("The answer is 3.")


def test_build_prompt_zero_shot():
    p = build_prompt("What is 2+2?", [{"question": "x", "answer": "y\n#### 1"}], k=0)
    assert p == "Question: What is 2+2?\nAnswer:"


def test_build_prompt_k_shot_includes_exemplars():
    ex = [{"question": "Q1", "answer": "sol one\n#### 1"},
          {"question": "Q2", "answer": "sol two\n#### 2"}]
    p = build_prompt("target?", ex, k=2)
    assert "Question: Q1" in p and "Question: Q2" in p
    assert "The answer is 1." in p and "The answer is 2." in p
    assert p.rstrip().endswith("Question: target?\nAnswer:")
    # k larger than pool uses the whole pool
    assert build_prompt("t", ex, k=5).count("Question:") == 3


def test_correct():
    assert correct("18", "18") is True
    assert correct(None, "18") is False
