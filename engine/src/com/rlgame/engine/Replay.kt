package com.rlgame.engine

import java.io.File
import kotlin.system.exitProcess

/**
 * Does a game replay identically after the same JVM has played other games in between?
 *
 * Plays key K from a saved start and keeps every turn's state, then plays --between other games
 * (different keys) to completion, then replays K and reports the first turn whose state differs,
 * with a diff. This isolates process-wide state that leaks between games (caches, statics,
 * identity hash codes), which the lockstep check in Determinism cannot see.
 *
 * Output:
 *   RLG replay identical-through <n> | RLG replay diverged-at <turn>, then RLG diff lines
 *
 * Args: --turns 150 --between 3 --players 2 --size small --map-seed 42 --save /tmp/rlgame-base.json --key seed-1
 *       --final-only true  compares only the last turn and never serializes mid-game
 */
fun main(args: Array<String>) {
    val turns = Headless.arg(args, "turns", "150").toInt()
    val between = Headless.arg(args, "between", "3").toInt()
    val players = Headless.arg(args, "players", "2").toInt()
    val size = Headless.arg(args, "size", "small")
    val mapSeed = Headless.arg(args, "map-seed", "42").toLong()
    val savePath = File(Headless.arg(args, "save", "/tmp/rlgame-base.json"))
    val key = Headless.arg(args, "key", "seed-1")
    val finalOnly = Headless.arg(args, "final-only", "false").toBoolean()

    Headless.boot()
    val save = if (savePath.isFile) savePath.readText()
        else Headless.save(Headless.newGame(players, size, mapSeed)).also { savePath.writeText(it) }

    val first = Headless.fromSave(save, key)
    val recorded = ArrayList<String>(turns)
    repeat(turns) { t ->
        first.nextTurn()
        if (!finalOnly || t == turns - 1)
            recorded += Headless.stateJson(first).toJson(com.badlogic.gdx.utils.JsonWriter.OutputType.minimal)
    }

    repeat(between) { i ->
        val other = Headless.fromSave(save, "$key-between-$i")
        repeat(turns) { other.nextTurn() }
    }

    val again = Headless.fromSave(save, key)
    var diverged: Int? = null
    for (t in 0 until turns) {
        again.nextTurn()
        if (finalOnly && t < turns - 1) continue
        val now = Headless.stateJson(again)
        val then = if (finalOnly) recorded.last() else recorded[t]
        if (now.toJson(com.badlogic.gdx.utils.JsonWriter.OutputType.minimal) != then) {
            diverged = again.turns
            val before = com.badlogic.gdx.utils.JsonReader().parse(then)
            Headless.diff(Headless.canonical(before), Headless.canonical(now)).forEach { println("RLG diff $it") }
            break
        }
    }
    println(diverged?.let { "RLG replay diverged-at $it" } ?: "RLG replay identical-through ${again.turns}")

    System.out.flush()
    exitProcess(0)
}
