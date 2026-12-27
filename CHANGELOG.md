# Changelog

## [0.7.0](https://github.com/Mvh18/parlora-tutor/compare/v0.6.0...v0.7.0) (2026-12-27)


### Features

* **core:** add pacing policy and speech speed to tts ([#142](https://github.com/Mvh18/parlora-tutor/issues/142)) ([2285025](https://github.com/Mvh18/parlora-tutor/commit/2285025470597177a082aa4ea5067127bf0223f8))
* **server:** bound the history sent to the llm ([#160](https://github.com/Mvh18/parlora-tutor/issues/160)) ([e63a23e](https://github.com/Mvh18/parlora-tutor/commit/e63a23e9b3937bade60dab75ec252dc64e8bf54e))
* **server:** change speech speed on spoken commands ([#159](https://github.com/Mvh18/parlora-tutor/issues/159)) ([24e766a](https://github.com/Mvh18/parlora-tutor/commit/24e766ab544a331c8729c8b48bb5c792896b3d11))
* **server:** compose the call prompt from level and topic ([#156](https://github.com/Mvh18/parlora-tutor/issues/156)) ([bf19104](https://github.com/Mvh18/parlora-tutor/commit/bf1910439f19339e8f31ad4bd396b9ad71a432f5))
* **server:** open the call with a question on the topic ([#158](https://github.com/Mvh18/parlora-tutor/issues/158)) ([30560b6](https://github.com/Mvh18/parlora-tutor/commit/30560b632b9a9272713cc14fb9f75f9d4eeabde3))
* **server:** pace each call by the learner's level ([#157](https://github.com/Mvh18/parlora-tutor/issues/157)) ([792d25b](https://github.com/Mvh18/parlora-tutor/commit/792d25b450edb984b170d6ccd1747595e3c443d3))


### Performance Improvements

* **server:** decode speech-to-text greedily by default ([#132](https://github.com/Mvh18/parlora-tutor/issues/132)) ([61b31d2](https://github.com/Mvh18/parlora-tutor/commit/61b31d2f7c9c77fb9ea6eb9dee05962ffc94ca1c))

## [0.6.0](https://github.com/Mvh18/parlora-tutor/compare/v0.5.0...v0.6.0) (2026-12-21)


### Features

* **web:** add a call page and publish the ice range on a lan address ([#128](https://github.com/Mvh18/parlora-tutor/issues/128)) ([74aea83](https://github.com/Mvh18/parlora-tutor/commit/74aea83b387db1b88f8973f9bf43276facbfca6a))


### Bug Fixes

* **server:** turn off onnxruntime telemetry ([#131](https://github.com/Mvh18/parlora-tutor/issues/131)) ([95b5df6](https://github.com/Mvh18/parlora-tutor/commit/95b5df689355bb2b5a16f92696bccde205ea6070))

## [0.5.0](https://github.com/Mvh18/parlora-tutor/compare/v0.4.0...v0.5.0) (2026-11-27)


### ⚠ BREAKING CHANGES

* **server:** accept pipecat's small-webrtc transport in call signalling ([#111](https://github.com/Mvh18/parlora-tutor/issues/111))

### Features

* **core:** add streaming domain ports ([#99](https://github.com/Mvh18/parlora-tutor/issues/99)) ([f440c6d](https://github.com/Mvh18/parlora-tutor/commit/f440c6dada9ee6b8a5558f5885a5abc1fa9d20e6))
* **server:** accept pipecat's small-webrtc transport in call signalling ([#111](https://github.com/Mvh18/parlora-tutor/issues/111)) ([724d1e9](https://github.com/Mvh18/parlora-tutor/commit/724d1e907824a57441cc7cb620a6f756ae7a5128))
* **server:** add call signalling under api v1 ([#108](https://github.com/Mvh18/parlora-tutor/issues/108)) ([0dc94a6](https://github.com/Mvh18/parlora-tutor/commit/0dc94a68ef14b41f3a85d8e767ea6929251db322))
* **server:** add kokoro text-to-speech on cpu or cuda ([#102](https://github.com/Mvh18/parlora-tutor/issues/102)) ([f27eb8f](https://github.com/Mvh18/parlora-tutor/commit/f27eb8f75c083eda06e0082a11834e940a020f72))
* **server:** add speech-to-text and streaming llm adapters ([#105](https://github.com/Mvh18/parlora-tutor/issues/105)) ([4b8b3e4](https://github.com/Mvh18/parlora-tutor/commit/4b8b3e48b8ad930c08cef2145b0779ab60321576))
* **server:** add the voice pipeline with turn detection and barge-in ([#106](https://github.com/Mvh18/parlora-tutor/issues/106)) ([d6a9727](https://github.com/Mvh18/parlora-tutor/commit/d6a9727641c11c3a6b7a54640210f01e0fda15e8))
* **server:** add turn latency metrics ([#109](https://github.com/Mvh18/parlora-tutor/issues/109)) ([7b8a43f](https://github.com/Mvh18/parlora-tutor/commit/7b8a43fefb1fef9103fa5f01c8bcf89abd84d755))


### Bug Fixes

* **server:** render the contract in the form release-please keeps ([#126](https://github.com/Mvh18/parlora-tutor/issues/126)) ([83beeaa](https://github.com/Mvh18/parlora-tutor/commit/83beeaa8e37bad51860febeb75d915bddd5d5294))

## [0.4.0](https://github.com/Mvh18/parlora-tutor/compare/v0.3.0...v0.4.0) (2026-10-29)


### Features

* **web:** add generated api client ([e127668](https://github.com/Mvh18/parlora-tutor/commit/e1276689626eb51de1457220c74d390b6255efa2)), closes [#37](https://github.com/Mvh18/parlora-tutor/issues/37)
* **web:** add minimal dev client with server status ([2199fbf](https://github.com/Mvh18/parlora-tutor/commit/2199fbfed5747b07ec873239db3750dadf24079f))
* **web:** scaffold minimal dev client ([ad1d86c](https://github.com/Mvh18/parlora-tutor/commit/ad1d86c0638112da8a2f107a1c377e7f3bcae96e)), closes [#37](https://github.com/Mvh18/parlora-tutor/issues/37)
* **web:** show server status ([8ce5e29](https://github.com/Mvh18/parlora-tutor/commit/8ce5e29c611bae5fcff0c75e31880abb0d3b8dc6)), closes [#37](https://github.com/Mvh18/parlora-tutor/issues/37)

## [0.3.0](https://github.com/Mvh18/parlora-tutor/compare/v0.2.0...v0.3.0) (2026-10-24)


### Features

* **server:** add app factory, problem details and catalogue api ([0ee4564](https://github.com/Mvh18/parlora-tutor/commit/0ee45646c358382e77fbddb9809bee56d599d696)), closes [#22](https://github.com/Mvh18/parlora-tutor/issues/22)
* **server:** add async database baseline with alembic ([45fb7c6](https://github.com/Mvh18/parlora-tutor/commit/45fb7c6aae94ffea5b154b67586b150f91dadd4e)), closes [#22](https://github.com/Mvh18/parlora-tutor/issues/22)
* **server:** add versioned health and catalogue api ([b6bbfd2](https://github.com/Mvh18/parlora-tutor/commit/b6bbfd26ce1bc829d7ac6bf8cb753f4f408fe50e))
* **server:** export openapi contract ([e979c66](https://github.com/Mvh18/parlora-tutor/commit/e979c66049f0ac8dc8d9c2dd3d3a1a8cc89715d8)), closes [#22](https://github.com/Mvh18/parlora-tutor/issues/22)


### Bug Fixes

* **deps:** patch filelock advisories ([22aabdf](https://github.com/Mvh18/parlora-tutor/commit/22aabdfac37b4d85d32a8064f3605350eabef865))
* **deps:** patch filelock advisories ([9e5f0dd](https://github.com/Mvh18/parlora-tutor/commit/9e5f0ddc8bf3da5913be308a009677b1985554bd)), closes [#32](https://github.com/Mvh18/parlora-tutor/issues/32)
* **release:** bump the openapi contract version ([274456c](https://github.com/Mvh18/parlora-tutor/commit/274456cc207779d90d62440f11fbfca5602fe4c8))
* **release:** bump the openapi contract version ([6a1bd68](https://github.com/Mvh18/parlora-tutor/commit/6a1bd68c8a824182171cbae62e595bf8509d98f3))

## [0.2.0](https://github.com/Mvh18/parlora-tutor/compare/v0.1.0...v0.2.0) (2026-10-22)


### Features

* **core:** add cefr levels ([c3ca061](https://github.com/Mvh18/parlora-tutor/commit/c3ca0611ed928eb481b10a8c4e2ab92c7f0c71af)), closes [#21](https://github.com/Mvh18/parlora-tutor/issues/21)
* **core:** add framework-free domain core ([9497194](https://github.com/Mvh18/parlora-tutor/commit/9497194d592ff76b58bfb57229903bb083332c99))
* **core:** add language codes and registry ([acf387d](https://github.com/Mvh18/parlora-tutor/commit/acf387d26c5ef27c4d8639af31646fed48b38b6e)), closes [#21](https://github.com/Mvh18/parlora-tutor/issues/21)
* **core:** add learner reference and session settings ([01a34db](https://github.com/Mvh18/parlora-tutor/commit/01a34dbae663720872beef16740595e664ebad21)), closes [#21](https://github.com/Mvh18/parlora-tutor/issues/21)
* **core:** add package scaffold and domain errors ([dd98d2b](https://github.com/Mvh18/parlora-tutor/commit/dd98d2b610fc56ed66fe40b33976cad7fd42514e)), closes [#21](https://github.com/Mvh18/parlora-tutor/issues/21)
* **core:** add provisional ports ([9562f1a](https://github.com/Mvh18/parlora-tutor/commit/9562f1abea123f0ef84e0f7a70401cda181bf08d)), closes [#21](https://github.com/Mvh18/parlora-tutor/issues/21)


### Bug Fixes

* **deps:** keep the dev container on python 3.12 and node 24 ([98c7e8c](https://github.com/Mvh18/parlora-tutor/commit/98c7e8c935d26f3749db6bbc1af8e8a6b5e03a41))
* **deps:** patch certifi and virtualenv advisories ([3ab53ff](https://github.com/Mvh18/parlora-tutor/commit/3ab53ff2a41a86c7cf0aac8ca4f421d4bba97896))
* **deps:** patch certifi and virtualenv advisories ([5931ec3](https://github.com/Mvh18/parlora-tutor/commit/5931ec3aee5cfda6fb078a993628868d837742d0)), closes [#24](https://github.com/Mvh18/parlora-tutor/issues/24)
* **release:** bump workspace versions in uv.lock ([727b383](https://github.com/Mvh18/parlora-tutor/commit/727b3835c83249fa25ec4ea0fe924fa91ba77d12))
* **release:** bump workspace versions in uv.lock ([7205537](https://github.com/Mvh18/parlora-tutor/commit/720553717163207bffb06ab6884a0f94c2dc6da1)), closes [#26](https://github.com/Mvh18/parlora-tutor/issues/26)

## Changelog

All notable changes to this project are documented here. This file is
maintained by [release-please](https://github.com/googleapis/release-please)
from [Conventional Commits](https://www.conventionalcommits.org/).
