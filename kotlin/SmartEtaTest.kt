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

private fun parseBooleanAt(s: String, pos: Int): Boolean {
    if (s.startsWith("true", pos)) return true
    if (s.startsWith("false", pos)) return false
    throw AssertionError("FAIL: expected boolean at $pos")
}

private fun findMatchingBracket(s: String, openPos: Int, openCh: Char, closeCh: Char): Int {
    checkCond(s[openPos] == openCh, "expected $openCh")
    var depth = 0
    var inStr = false
    for (i in openPos until s.length) {
        val c = s[i]
        if (c == '"' && (i == 0 || s[i - 1] != '\\')) {
            inStr = !inStr
        } else if (!inStr) {
            if (c == openCh) {
                depth++
            } else if (c == closeCh) {
                depth--
                if (depth == 0) return i
            }
        }
    }
    throw AssertionError("FAIL: unmatched $openCh")
}

private fun parseDoubleArrayAt(s: String, openPos: Int): DoubleArray {
    val closePos = findMatchingBracket(s, openPos, '[', ']')
    val inner = s.substring(openPos + 1, closePos).trim()
    if (inner.isEmpty()) return DoubleArray(0)
    val parts = inner.split(",")
    return DoubleArray(parts.size) { parts[it].trim().toDouble() }
}

private fun runMultiFactorParity(json: String): Pair<Int, Int> {
    val sectionStart = findKey(json, 0, json.length, "multifactor_cases")
    checkCond(sectionStart >= 0, "multifactor_cases key")
    val end = findMatchingBracket(json, sectionStart, '[', ']')
    var cur = sectionStart + 1
    var cases = 0
    var steps = 0

    while (cur < end) {
        val nameP = findKey(json, cur, end, "name")
        if (nameP < 0) break
        val name = parseStringAt(json, nameP)
        val totalsP = findKey(json, nameP, end, "totals")
        val totals = parseDoubleArrayAt(json, totalsP)
        val smP = findKey(json, totalsP, end, "smoothness")
        val stP = findKey(json, smP, end, "start_time")
        val stepsP = findKey(json, stP, end, "steps")
        val arrEnd = findMatchingBracket(json, stepsP, '[', ']')

        val eta = MultiFactorEta(
            totals = totals,
            smoothness = parseDoubleAt(json, smP),
            startTime = parseDoubleAt(json, stP)
        )

        var sc = stepsP + 1
        while (sc < arrEnd) {
            val objStart = json.indexOf('{', sc)
            if (objStart < 0 || objStart >= arrEnd) break
            val objEnd = findMatchingBracket(json, objStart, '{', '}')

            val compP = findKey(json, objStart, objEnd, "completed")
            val tsP = findKey(json, compP, objEnd, "timestamp")
            val expP = findKey(json, tsP, objEnd, "expected_eta")
            val fmtP = findKey(json, expP, objEnd, "expected_formatted")

            val got = eta.update(parseDoubleArrayAt(json, compP), parseDoubleAt(json, tsP))
            if (json.startsWith("null", expP)) {
                checkCond(got == null, "$name expected null")
            } else {
                val want = parseDoubleAt(json, expP)
                checkCond(got != null && abs(got - want) <= 1e-6, "$name got=$got want=$want")
            }
            val wantFmt = parseStringAt(json, fmtP)
            checkCond(eta.formatEta() == wantFmt, "$name fmt got=${eta.formatEta()} want=$wantFmt")
            steps++
            sc = objEnd + 1
        }
        cases++
        cur = arrEnd + 1
    }
    checkCond(cases == 3 && steps == 22, "all 3 multifactor cases parsed")
    return Pair(cases, steps)
}

private fun runStageParity(json: String): Pair<Int, Int> {
    val sectionStart = findKey(json, 0, json.length, "stage_cases")
    checkCond(sectionStart >= 0, "stage_cases key")
    val end = findMatchingBracket(json, sectionStart, '[', ']')
    var cur = sectionStart + 1
    var cases = 0
    var steps = 0

    while (cur < end) {
        val nameP = findKey(json, cur, end, "name")
        if (nameP < 0) break
        val name = parseStringAt(json, nameP)
        val priorsP = findKey(json, nameP, end, "priors")
        val priors = parseDoubleArrayAt(json, priorsP)
        val secP = findKey(json, priorsP, end, "priors_are_seconds")
        val priorsAreSeconds = parseBooleanAt(json, secP)
        val smP = findKey(json, secP, end, "smoothness")
        val stepsP = findKey(json, smP, end, "steps")
        val arrEnd = findMatchingBracket(json, stepsP, '[', ']')

        val eta = StageEta(
            priors = priors,
            priorsAreSeconds = priorsAreSeconds,
            smoothness = parseDoubleAt(json, smP)
        )

        var sc = stepsP + 1
        while (sc < arrEnd) {
            val objStart = json.indexOf('{', sc)
            if (objStart < 0 || objStart >= arrEnd) break
            val objEnd = findMatchingBracket(json, objStart, '{', '}')

            val actP = findKey(json, objStart, objEnd, "action")
            val action = parseStringAt(json, actP)
            val tsP = findKey(json, objStart, objEnd, "timestamp")
            val ts = parseDoubleAt(json, tsP)

            val got: Double?
            when (action) {
                "start" -> {
                    val idxP = findKey(json, objStart, objEnd, "index")
                    val totP = findKey(json, objStart, objEnd, "total")
                    eta.startStage(
                        index = parseDoubleAt(json, idxP).toInt(),
                        total = parseDoubleAt(json, totP),
                        timestamp = ts
                    )
                    sc = objEnd + 1
                    continue
                }
                "update" -> {
                    val compP = findKey(json, objStart, objEnd, "completed")
                    got = eta.update(parseDoubleAt(json, compP), ts)
                }
                "finish" -> {
                    eta.finishStage(ts)
                    got = eta.etaSeconds
                }
                else -> throw AssertionError("FAIL: unknown action $action")
            }

            val expP = findKey(json, objStart, objEnd, "expected_eta")
            val fmtP = findKey(json, objStart, objEnd, "expected_formatted")
            if (json.startsWith("null", expP)) {
                checkCond(got == null, "$name t=$ts expected null")
            } else {
                val want = parseDoubleAt(json, expP)
                checkCond(got != null && abs(got - want) <= 1e-6, "$name t=$ts got=$got want=$want")
            }
            val wantFmt = parseStringAt(json, fmtP)
            checkCond(eta.formatEta() == wantFmt, "$name t=$ts fmt got=${eta.formatEta()} want=$wantFmt")
            steps++
            sc = objEnd + 1
        }
        cases++
        cur = arrEnd + 1
    }
    checkCond(cases == 3 && steps == 26, "all 3 stage cases parsed")
    return Pair(cases, steps)
}

private fun runLifecycleTests() {
    // MultiFactorEta validation and lifecycle
    var threw = false
    try {
        MultiFactorEta(DoubleArray(0))
    } catch (_: IllegalArgumentException) {
        threw = true
    }
    checkCond(threw, "empty totals throws")

    val mf = MultiFactorEta(totals = doubleArrayOf(100.0, 200.0), startTime = 0.0)
    checkCond(mf.etaSeconds == null && !mf.isDone && !mf.isPaused && !mf.isStalled, "mf initial state")
    val e1 = mf.update(doubleArrayOf(10.0, 20.0), 2.0)
    checkCond(e1 != null && abs(e1 - 18.0) < 1e-6, "mf first update")
    checkCond(abs(mf.progress - 0.1) < 1e-9 && abs(mf.elapsed - 2.0) < 1e-9, "mf progress/elapsed")

    val p1 = mf.predict(4.0)
    checkCond(p1 != null && abs(p1 - 16.0) < 1e-6, "mf predict")
    checkCond(abs((mf.etaSeconds ?: -1.0) - 18.0) < 1e-6, "mf predict side-effect free")

    mf.pause(2.0)
    checkCond(mf.isPaused, "mf paused")
    mf.resume(12.0)
    checkCond(!mf.isPaused, "mf resumed")
    val e2 = mf.advance(doubleArrayOf(10.0, 20.0), 14.0)
    checkCond(e2 != null && abs(e2 - 16.0) < 1e-6, "mf advance after pause/resume")

    mf.update(doubleArrayOf(20.0, 40.0), 17.0)
    checkCond(mf.isStalled, "mf stalled")

    mf.setTotals(doubleArrayOf(200.0, 400.0))
    checkCond(mf.weights.size == 2 && mf.dimensionCount == 2 && !mf.isDone, "mf setTotals")

    val doneEta = mf.update(doubleArrayOf(200.0, 400.0), 25.0)
    checkCond(doneEta == 0.0 && mf.isDone && !mf.isStalled && mf.predict(30.0) == 0.0, "mf done")

    mf.reset(totals = doubleArrayOf(50.0), initial = doubleArrayOf(25.0), startTime = 10.0)
    checkCond(mf.dimensionCount == 1 && abs(mf.progress - 0.5) < 1e-9 && !mf.isDone, "mf reset")

    // StageEta validation and lifecycle
    threw = false
    try {
        StageEta(DoubleArray(0))
    } catch (_: IllegalArgumentException) {
        threw = true
    }
    checkCond(threw, "empty priors throws")

    val st = StageEta(priors = doubleArrayOf(10.0, 20.0), priorsAreSeconds = true, startTime = 0.0)
    checkCond(st.stageIndex == -1 && st.stageCount == 2 && !st.isDone, "stage initial state")

    threw = false
    try {
        st.update(10.0, 1.0)
    } catch (_: IllegalStateException) {
        threw = true
    }
    checkCond(threw, "stage update without active stage throws")

    st.startStage(0, 100.0, timestamp = 0.0)
    val se1 = st.update(50.0, 5.0)
    checkCond(se1 != null && se1 > 0.0 && st.stageEtaSeconds != null, "stage 0 update")
    checkCond(abs(st.progress - (5.0 / 30.0)) < 1e-9, "stage weighted progress")

    st.setStageTotal(200.0)
    val se2 = st.advance(50.0, 10.0)
    checkCond(se2 != null && se2 > 0.0, "stage advance after setStageTotal")
    checkCond((st.predict(12.0) ?: -1.0) >= 0.0, "stage predict")

    st.pause(12.0)
    checkCond(st.isPaused, "stage paused")
    st.resume(22.0)
    checkCond(!st.isPaused, "stage resumed")

    st.startStage(1, 100.0, timestamp = 30.0)
    val durs = st.stageDurations
    checkCond(durs.size == 2 && durs[0] != null && abs(durs[0]!! - 20.0) < 1e-6 && durs[1] == null,
        "stage 0 duration excludes pause")

    st.update(100.0, 50.0)
    st.finishStage(50.0)
    checkCond(st.isDone && st.etaSeconds == 0.0 && st.predict(60.0) == 0.0, "all stages done")
    checkCond(abs(st.progress - 1.0) < 1e-9, "stage progress 1.0")
}

fun main() {
    val json = String(Files.readAllBytes(Paths.get("../spec/test_vectors.json")), StandardCharsets.UTF_8)
    val casesStart = findKey(json, 0, json.length, "cases")
    checkCond(casesStart >= 0, "cases key")
    val end = findMatchingBracket(json, casesStart, '[', ']')
    var cur = casesStart + 1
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
        val arrEnd = findMatchingBracket(json, stepsP, '[', ']')

        val eta = SmartEta(
            total = parseDoubleAt(json, totP),
            startTime = parseDoubleAt(json, stP),
            smoothness = parseDoubleAt(json, smP),
            minUpdateInterval = parseDoubleAt(json, miP)
        )

        var sc = stepsP + 1
        while (sc < arrEnd) {
            val objStart = json.indexOf('{', sc)
            if (objStart < 0 || objStart >= arrEnd) break
            val objEnd = findMatchingBracket(json, objStart, '{', '}')

            val compP = findKey(json, objStart, objEnd, "completed")
            val tsP = findKey(json, objStart, objEnd, "timestamp")
            val expP = findKey(json, objStart, objEnd, "expected_eta")
            val fmtP = findKey(json, objStart, objEnd, "expected_formatted")
            val p10P = findKey(json, objStart, objEnd, "expected_p10")
            val p90P = findKey(json, objStart, objEnd, "expected_p90")
            val rngP = findKey(json, objStart, objEnd, "expected_range")

            val got = eta.update(parseDoubleAt(json, compP), parseDoubleAt(json, tsP))
            if (json.startsWith("null", expP)) {
                checkCond(got == null, "$name expected null")
            } else {
                val want = parseDoubleAt(json, expP)
                checkCond(got != null && abs(got - want) <= 1e-6, "$name got=$got want=$want")
            }
            val wantFmt = parseStringAt(json, fmtP)
            checkCond(eta.formatEta() == wantFmt, "$name fmt got=${eta.formatEta()} want=$wantFmt")

            val gotP10 = eta.etaP10
            val gotP90 = eta.etaP90
            val snap = eta.snapshot()
            checkCond(snap.etaP10 == gotP10 && snap.etaP90 == gotP90, "$name snapshot p10/p90 mismatch")

            if (json.startsWith("null", p10P)) {
                checkCond(gotP10 == null, "$name expected p10 null")
            } else {
                val wantP10 = parseDoubleAt(json, p10P)
                checkCond(gotP10 != null && abs(gotP10 - wantP10) <= 1e-6, "$name p10 got=$gotP10 want=$wantP10")
            }
            if (json.startsWith("null", p90P)) {
                checkCond(gotP90 == null, "$name expected p90 null")
            } else {
                val wantP90 = parseDoubleAt(json, p90P)
                checkCond(gotP90 != null && abs(gotP90 - wantP90) <= 1e-6, "$name p90 got=$gotP90 want=$wantP90")
            }

            val bounds = eta.etaBounds()
            if (gotP10 == null || gotP90 == null) {
                checkCond(bounds == null, "$name expected null etaBounds")
            } else {
                checkCond(bounds != null && bounds.first == gotP10 && bounds.second == gotP90, "$name etaBounds mismatch")
            }

            val wantRng = parseStringAt(json, rngP)
            checkCond(eta.formatEtaRange() == wantRng, "$name range got=${eta.formatEtaRange()} want=$wantRng")
            checkCond(formatEtaRange(gotP10, gotP90) == wantRng, "$name top-level range mismatch")

            steps++
            sc = objEnd + 1
        }
        cases++
        cur = arrEnd + 1
    }
    checkCond(cases == 6 && steps > 50, "all 6 spec cases parsed")

    val (mfCases, mfSteps) = runMultiFactorParity(json)
    val (stCases, stSteps) = runStageParity(json)
    runLifecycleTests()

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
    checkCond(formatEtaRange(null, 10.0) == "--:--", "formatEtaRange null low")
    checkCond(formatEtaRange(10.0, null) == "--:--", "formatEtaRange null high")
    checkCond(formatEtaRange(Double.NaN, 10.0) == "--:--", "formatEtaRange NaN")
    checkCond(formatEtaRange(10.0, 10.0) == "10s", "formatEtaRange equal")
    checkCond(formatEtaRange(75.0, 130.0) == "1m 15s - 2m 10s", "formatEtaRange distinct")

    // Uncertainty lifecycle: setTotal, pause/resume, reset
    val uncEst = SmartEta(total = 100.0, startTime = 0.0)
    checkCond(uncEst.etaP10 == null && uncEst.etaP90 == null && uncEst.etaBounds() == null, "unc initial null")
    uncEst.update(20.0, 2.0)
    checkCond(uncEst.etaP10 != null && uncEst.etaP90 != null && uncEst.etaP10!! <= uncEst.etaP90!!, "unc bounds populated")
    uncEst.setTotal(200.0)
    checkCond(uncEst.etaP10 != null && uncEst.etaP90 != null && uncEst.etaP90!! > uncEst.etaP10!!, "unc setTotal recomputed")
    uncEst.pause(2.0)
    uncEst.resume(12.0)
    uncEst.update(40.0, 14.0)
    checkCond(uncEst.etaP10 != null && uncEst.etaP90 != null, "unc after pause/resume")
    uncEst.setTotal(40.0)
    checkCond(uncEst.etaP10 == 0.0 && uncEst.etaP90 == 0.0 && uncEst.formatEtaRange() == "0s", "unc finished via setTotal")
    uncEst.reset(100.0, 0.0)
    checkCond(uncEst.etaP10 == null && uncEst.etaP90 == null && uncEst.etaBounds() == null, "unc reset clears bounds")

    println(
        "All Kotlin tests passed! (1D: $cases cases/$steps steps, " +
            "MultiFactor: $mfCases cases/$mfSteps steps, Stage: $stCases cases/$stSteps steps)"
    )
}
