package io.smarteta

import java.nio.charset.StandardCharsets
import java.nio.file.Files
import java.nio.file.Paths
import kotlin.math.abs

/**
 * Zero-dependency Kotlin test runner verifying exact 1:1 parity against
 * `../spec/test_vectors.json` plus Kotlin-specific edge cases (`etaDuration`,
 * atomic `reset`, locale-independent formatting).
 *
 * Run with:
 *   kotlinc SmartEta.kt SmartEtaTest.kt -include-runtime -d smarteta-test.jar
 *   java -jar smarteta-test.jar
 */
private fun checkCond(cond: Boolean, msg: String) {
    if (!cond) throw AssertionError("FAIL: $msg")
}

private fun findKey(s: String, from: Int, end: Int, key: String): Int {
    val pat = "\"$key\""
    val idx = s.indexOf(pat, from)
    if (idx < 0 || idx >= end) return -1
    val colon = s.indexOf(':', idx + pat.length)
    if (colon < 0 || colon >= end) return -1
    var p = colon + 1
    while (p < end && s[p].isWhitespace()) p++
    return p
}

private fun parseDoubleAt(s: String, pos: Int): Double {
    var p = pos
    while (p < s.length && (s[p] in '0'..'9' || s[p] in ".-+eE")) p++
    return s.substring(pos, p).toDouble()
}

private fun parseStringAt(s: String, pos: Int): String {
    checkCond(s[pos] == '"', "expected quote")
    val end = s.indexOf('"', pos + 1)
    return s.substring(pos + 1, end)
}

fun main() {
    val json = String(Files.readAllBytes(Paths.get("../spec/test_vectors.json")), StandardCharsets.UTF_8)
    var cur = 0
    val end = json.length
    var cases = 0
    var steps = 0

    while (cur < end) {
        val nameP = findKey(json, cur, end, "name")
        if (nameP < 0) break
        val name = parseStringAt(json, nameP)
        val totP = findKey(json, nameP, end, "total")
        val stP = findKey(json, totP, end, "start_time")
        val smP = findKey(json, stP, end, "smoothness")
        val miP = findKey(json, smP, end, "min_update_interval")
        val stepsP = findKey(json, miP, end, "steps")
        val arrEnd = json.indexOf(']', stepsP)

        val eta = SmartEta(
            total = parseDoubleAt(json, totP),
            startTime = parseDoubleAt(json, stP),
            smoothness = parseDoubleAt(json, smP),
            minUpdateInterval = parseDoubleAt(json, miP)
        )

        var sc = stepsP
        while (sc < arrEnd) {
            val compP = findKey(json, sc, arrEnd, "completed")
            if (compP < 0) break
            val tsP = findKey(json, compP, arrEnd, "timestamp")
            val expP = findKey(json, tsP, arrEnd, "expected_eta")
            val fmtP = findKey(json, expP, arrEnd, "expected_formatted")

            val got = eta.update(parseDoubleAt(json, compP), parseDoubleAt(json, tsP))
            if (json.startsWith("null", expP)) {
                checkCond(got == null, "$name expected null")
            } else {
                val want = parseDoubleAt(json, expP)
                checkCond(got != null && abs(got - want) <= 1e-6, "$name got=$got want=$want")
            }
            val wantFmt = parseStringAt(json, fmtP)
            checkCond(eta.formatEta() == wantFmt, "$name fmt got=${eta.formatEta()} want=$wantFmt")
            steps++
            sc = fmtP + 1
        }
        cases++
        cur = arrEnd + 1
    }
    checkCond(cases == 6 && steps > 50, "all 6 spec cases parsed")

    // Kotlin-specific checks: etaDuration overflow -> null, atomic reset, formatting
    val huge = SmartEta(total = 1e20, startTime = 0.0)
    huge.update(1.0, 1.0)
    checkCond(huge.etaDuration == null, "huge etaDuration must be null, not Duration.INFINITE")

    val est = SmartEta(total = 100.0, startTime = 0.0, smoothness = 0.5, minUpdateInterval = 0.25)
    est.update(40.0, 2.0)
    var threw = false
    try {
        est.reset(-1.0)
    } catch (_: IllegalArgumentException) {
        threw = true
    }
    checkCond(threw && est.completed == 40.0, "atomic reset")
    est.reset(200.0, 10.0)
    checkCond(est.total == 200.0 && est.completed == 0.0 && est.smoothness == 0.5, "reset preserved")

    checkCond(SmartEta.formatEta(90000.0) == "1d 01h", "formatEta 90000")
    checkCond(SmartEta.formatSpeed(null) == "-- B/s", "formatSpeed null")
    checkCond(SmartEta.formatSpeed(12.34, "items") == "12.3 items/s", "formatSpeed items")

    println("All Kotlin tests passed! ($cases cases, $steps steps)")
}
