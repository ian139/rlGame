package com.rlgame.engine

import com.unciv.logic.GameInfo
import java.io.File
import java.util.Collections
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlin.math.sqrt
import kotlin.system.exitProcess

/**
 * 1v1 duels on fixed saved starts: does a [SearchAgent] beat Unciv's built-in AI?
 *
 * Starts: --starts N saved games (2 random major civs, pangaea, --size), created once under
 * --start-dir and reused, so every run plays the same worlds. Every game uses gameId "duel".
 *
 *   --mode baseline   one game per start, both civs built-in AI (game length, victory types, seat bias)
 *   --mode search     two games per start, the searcher in each seat in turn
 *
 * A game ends at a victory, an elimination, or --max-turns. At the cap the higher total score
 * wins ("cap"). In search mode a start scores the mean of its two games (1 win, 0 loss), so a
 * searcher that changes nothing scores exactly 0.5 per start.
 *
 * Output: one RLG game line per game, then RLG summary lines.
 *
 * Args: --mode search --starts 30 --size small --max-turns 300 --threads 30
 *       --decisions tech,policy --horizon 20 --rollouts 2 --start-dir ~/.cache/rlgame/starts
 */
object Duel {
    /** The winning civ's ID once the game is decided, else null. */
    fun outcome(game: GameInfo): String? {
        val majors = game.civilizations.filter { it.isMajorCiv }
        majors.firstOrNull { it.victoryManager.hasWon() }?.let { return it.civID }
        val alive = majors.filter { it.isAlive() }
        return if (alive.size == 1) alive[0].civID else null
    }

    class Game(
        val start: Int, val searcher: String?, val winner: String, val how: String,
        val turns: Int, val scores: Map<String, Double>, val decisions: Int, val rolloutTurns: Long, val secs: Double,
    )

    fun play(start: Int, save: String, searcher: String?, maxTurns: Int, agentFor: (String) -> SearchAgent): Game {
        val t0 = System.nanoTime()
        val game = Headless.fromSave(save, "duel")
        val majors = game.civilizations.filter { it.isMajorCiv }.map { it.civID }
        val agent = searcher?.let(agentFor)
        var winner: String? = null
        var how = "cap"
        while (game.turns < maxTurns) {
            agent?.beforeTurn(game)
            game.nextTurn()
            winner = outcome(game)
            if (winner != null) {
                how = game.getCivilization(winner).victoryManager.getVictoryTypeAchieved() ?: "elimination"
                break
            }
        }
        val scores = majors.associateWith { game.getCivilization(it).calculateTotalScore().toDouble() }
        if (winner == null) winner = scores.maxByOrNull { it.value }!!.key
        return Game(start, searcher, winner, how, game.turns, scores, agent?.decisionsMade ?: 0,
            agent?.rolloutTurns ?: 0, (System.nanoTime() - t0) / 1e9)
    }

    /** Starts numbered first until first+n, each created once (seeded by its number) and then reused. */
    fun loadStarts(dir: File, first: Int, n: Int, size: String): Map<Int, String> {
        dir.mkdirs()
        val nations = Headless.majorNations()
        return (first until first + n).associateWith { i ->
            val f = File(dir, "start-%03d.json".format(i))
            if (!f.isFile) {
                val rng = java.util.Random(1000L + i)
                val pair = nations.shuffled(rng).take(2)
                f.writeText(Headless.save(Headless.newGame(2, size, 1000L + i, pair)))
            }
            f.readText()
        }
    }
}

fun main(args: Array<String>) {
    val mode = Headless.arg(args, "mode", "search")
    val nStarts = Headless.arg(args, "starts", "30").toInt()
    val firstStart = Headless.arg(args, "first-start", "0").toInt()
    val size = Headless.arg(args, "size", "small")
    val maxTurns = Headless.arg(args, "max-turns", "300").toInt()
    val threads = Headless.arg(args, "threads", "30").toInt()
    val decisions = Headless.arg(args, "decisions", "tech,policy").split(",").toSet()
    val horizon = Headless.arg(args, "horizon", "20").toInt()
    val rollouts = Headless.arg(args, "rollouts", "2").toInt()
    val startDir = File(Headless.arg(args, "start-dir", System.getProperty("user.home") + "/.cache/rlgame/starts").replaceFirst("~", System.getProperty("user.home")), "$size-p2")

    Headless.boot()
    val starts = Duel.loadStarts(startDir, firstStart, nStarts, size)
    println("RLG setup mode $mode starts $firstStart..${firstStart + nStarts - 1} size $size max-turns $maxTurns threads $threads" +
        (if (mode == "search") " decisions ${decisions.joinToString(",")} horizon $horizon rollouts $rollouts" else ""))

    data class Job(val start: Int, val searcher: String?)
    val jobs = starts.keys.sorted().flatMap { i ->
        if (mode == "baseline") listOf(Job(i, null))
        else Headless.fromSave(starts.getValue(i), "duel").civilizations.filter { it.isMajorCiv }.map { Job(i, it.civID) }
    }

    val results = Collections.synchronizedList(ArrayList<Duel.Game>())
    val pool = Executors.newFixedThreadPool(threads)
    val t0 = System.nanoTime()
    for (job in jobs) pool.submit {
        try {
            val g = Duel.play(job.start, starts.getValue(job.start), job.searcher, maxTurns) { SearchAgent(it, decisions, horizon, rollouts) }
            results += g
            synchronized(System.out) {
                println("RLG game start %03d searcher %s winner %s how %s turns %d scores %s decisions %d rollout-turns %d secs %.1f".format(
                    g.start, g.searcher ?: "none", g.winner, g.how, g.turns,
                    g.scores.entries.joinToString(",") { "${it.key}:${it.value.toInt()}" }, g.decisions, g.rolloutTurns, g.secs))
            }
        } catch (e: Throwable) {
            System.err.println("start ${job.start} searcher ${job.searcher} failed: $e")
            e.printStackTrace()
        }
    }
    pool.shutdown()
    pool.awaitTermination(48, TimeUnit.HOURS)
    val wall = (System.nanoTime() - t0) / 1e9

    val how = results.groupingBy { it.how }.eachCount()
    println("RLG summary games ${results.size} wall-secs %.0f mean-turns %.0f victory-types %s".format(
        wall, results.map { it.turns }.average(), how))

    if (mode == "baseline") {
        val firstSeatWins = results.count { g ->
            g.winner == Headless.fromSave(starts.getValue(g.start), "duel").civilizations.first { it.isMajorCiv }.civID
        }
        println("RLG summary first-seat-wins $firstSeatWins/${results.size}")
    } else {
        val perStart = results.groupBy { it.start }.filterValues { it.size == 2 }
            .mapValues { (_, gs) -> gs.map { if (it.winner == it.searcher) 1.0 else 0.0 }.average() }.values.toList()
        val n = perStart.size
        val mean = perStart.average()
        val sd = sqrt(perStart.sumOf { (it - mean) * (it - mean) } / (n - 1).coerceAtLeast(1))
        val se = sd / sqrt(n.toDouble())
        val wins = results.count { it.winner == it.searcher }
        val capWins = results.count { it.winner == it.searcher && it.how == "cap" }
        println("RLG summary searcher-wins $wins/${results.size} (cap-adjudicated $capWins) " +
            "per-start-mean %.3f se %.3f ci95 [%.3f, %.3f] starts %d".format(mean, se, mean - 1.96 * se, mean + 1.96 * se, n))
        println("RLG summary starts-swept-by-searcher ${perStart.count { it == 1.0 }} split ${perStart.count { it == 0.5 }} swept-by-builtin ${perStart.count { it == 0.0 }}")
    }

    System.out.flush()
    exitProcess(0)
}
