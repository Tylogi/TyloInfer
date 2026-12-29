#pragma once

inline constexpr char d1_request[] = R"({
    "model": "fixture",
    "state": "A payment was submitted twice.",
    "questions": {
        "duplicate": {"type":"noul", "instructions":"Was this payment duplicated?"},
        "priority": {"type":"score", "instructions":"Set a priority.", "criteria":["routine","important","urgent"]},
        "handling": {"type":"choice", "instructions":"Which team should handle this?",
                     "criteria":{"shipping":"Delivery issues","billing":"Payments and refunds"}}
    }
})";
