package com.rlgame.engine

import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicLong
import kotlin.system.exitProcess

/**
 * How many game-turns per second does one JVM sustain with many games in parallel?
 *
 * Each worker thread loads the same saved start with its own gameId (so games differ) and
 * plays all-AI turns. Reported per thread count:
 *   RLG threads <n> games <g> turns <t> secs <s> turns/s <x> games/h <y> decision-points/s <z> failures <f>
 * "games/h" assumes --turns-per-game turns per game; decision points are a proxy
 * (units + cities + 2 per living major civ per turn; see Headless.decisionPoints).
 *
 * Game keys depend only on worker and game index, so a key played at several thread counts must
 * end in the same state. That checks determinism under parallel play:
 *   RLG parallel-determinism compared <k> mismatched <m>
 *
 * Args: --threads 1,8,16,30 --games-per-thread 2 --turns-per-game 150 --players 2 --size small --map-seed 42
 */
fun main(args: Array<String>) {
    val threadCounts = Headless.arg(args, "threads", "1,8,16,30").split(",").map { it.trim().toInt() }
    val gamesPerThread = Headless.arg(args, "games-per-thread", "2").toInt()
    val turnsPerGame = Headless.arg(args, "turns-per-game", "150").toInt()
    val players = Headless.arg(args, "players", "2").toInt()
    val size = Headless.arg(args, "size", "small")
    val mapSeed = Headless.arg(args, "map-seed", "42").toLong()

    Headless.boot()
    val save = Headless.save(Headless.newGame(players, size, mapSeed))
    println("RLG setup players $players size $size turns-per-game $turnsPerGame games-per-thread $gamesPerThread cores ${Runtime.getRuntime().availableProcessors()}")

    // Warm-up: JIT and ruleset caches, not timed.
    Headless.fromSave(save, "warmup").let { g -> repeat(30) { g.nextTurn() } }

    val finalDigests = ConcurrentHashMap<String, String>()
    val compared = AtomicLong()
    val mismatched = AtomicLong()

    for (n in threadCounts) {
        val turns = AtomicLong()
        val decisions = AtomicLong()
        val failures = AtomicLong()
        val pool = Executors.newFixedThreadPool(n)
        val t0 = System.nanoTime()
        for (w in 0 until n) pool.submit {
            repeat(gamesPerThread) { g ->
                try {
                    val key = "w$w-g$g"
                    val game = Headless.fromSave(save, key)
                    repeat(turnsPerGame) {
                        game.nextTurn()
                        turns.incrementAndGet()
                        decisions.addAndGet(Headless.decisionPoints(game).toLong())
                    }
                    val digest = Headless.exactDigest(Headless.stateJson(game))
                    val earlier = finalDigests.putIfAbsent(key, digest)
                    if (earlier != null) {
                        compared.incrementAndGet()
                        if (earlier != digest) mismatched.incrementAndGet()
                    }
                } catch (e: Throwable) {
                    failures.incrementAndGet()
                    System.err.println("worker $w game $g failed: $e")
                }
            }
        }
        pool.shutdown()
        pool.awaitTermination(2, TimeUnit.HOURS)
        val secs = (System.nanoTime() - t0) / 1e9
        val tps = turns.get() / secs
        println(String.format(
            "RLG threads %d games %d turns %d secs %.1f turns/s %.0f games/h %.0f decision-points/s %.0f failures %d",
            n, n * gamesPerThread, turns.get(), secs, tps, tps / turnsPerGame * 3600, decisions.get() / secs, failures.get()))
    }
    println("RLG parallel-determinism compared ${compared.get()} mismatched ${mismatched.get()}")

    System.out.flush()
    exitProcess(0)
}
