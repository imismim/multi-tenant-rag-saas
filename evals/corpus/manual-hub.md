# Talvik Hub: user manual

Article number: TH-300. The Talvik Hub connects lamps that have only Bluetooth or Zigbee to your home network, so that they can be controlled from anywhere. Lamps with built-in Wi-Fi, such as the Fjell F5, do not need it.

## What the hub can do

- Control up to 64 lamps from outside your home
- Run schedules and scenes even when the internet connection has failed
- Connect wall switches and motion sensors to lamps
- Pass on lamps to home systems that support Matter

One hub is enough for most apartments. The range is about 12 metres through one wall and 30 metres in open space. Zigbee lamps that are plugged in all the time pass on the signal and extend the range; Bluetooth lamps do not. A home can have up to three hubs, which share the lamps between them automatically.

## What is in the box

- Hub
- Network cable, 1 metre
- USB-C power supply, 5 volts and 10 watts
- Wall mount with two adhesive strips

The hub has no battery. If the power fails, it starts again by itself, which takes about 90 seconds.

## Where to put it

Place the hub in the middle of your home, at least one metre from the router, microwave ovens and large metal objects. Do not put it in a closed cabinet. It can lie flat or hang on a wall. The room temperature may be between 0 and 40 degrees Celsius.

## Setting it up

1. Connect the hub to your router with the network cable. The first setup is possible only with a cable.
2. Plug in the power supply and wait until the ring lights up white.
3. Open the Talvik app and choose "Add hub".
4. Scan the code on the underside, or enter the eight digits printed below it.
5. If you prefer Wi-Fi, choose your network in the app afterwards and remove the cable.

The hub needs an internet connection for the setup and for updates. It uses port 8883 for the connection to our servers. In a company network, this port must be open for outgoing traffic. No incoming port is required.

## Meaning of the light ring

| Light | Meaning |
|---|---|
| White, steady | Everything works |
| White, pulsing | Waiting for lamps |
| Blue, turning | Update is being installed |
| Yellow, steady | No internet, local control works |
| Red, blinking | No connection to the router |
| Off | No power, or the light was switched off in the app |

The ring can be dimmed or switched off in the app, for example if the hub is in a bedroom.

## Adding lamps and accessories

Press the button on the top of the hub briefly. It searches for lamps for three minutes. Put the lamp in pairing mode during this time. New Zigbee lamps are found without any preparation when they are plugged in.

Lamps from other manufacturers can be connected if they support Zigbee 3.0. Switching, dimming and colour temperature work with them, but firmware updates do not.

The wall switch TH-SW1 and the motion sensor TH-MS1 use a coin cell of the type CR2450, which lasts about three years. The app warns you when the battery falls below 15 percent.

### Motion sensor settings

The sensor detects movement at a distance of up to 7 metres and an angle of 110 degrees. Mount it at a height of 2 metres and do not point it at a radiator. After the last movement, the light stays on for 90 seconds; you can choose any value between 15 seconds and 30 minutes. You can also set it to work only when it is dark.

## Moving to a new hub

If you replace the hub, connect the new one while the old one is still running. Choose "Replace hub" in the app. Lamps, scenes and schedules are copied in about ten minutes. If the old hub is broken, the app restores the last backup. A backup is made every night, and the last seven are kept.

## Security

The hub accepts only software signed by Talvik. The connection to our servers is encrypted. Remote access can be switched off in the app under "Hub > Remote access"; the hub can then be reached only from your home network.

Change of ownership: before you sell the hub or give it away, reset it. Otherwise the new owner cannot add it to an account.

## Resetting

Use a paper clip to press the recessed button on the back for 15 seconds, until the ring turns red. All lamps have to be connected again afterwards, unless you restore a backup. A short press on the same button only restarts the hub and deletes nothing.

## Troubleshooting

**The hub does not find a lamp.** Bring the lamp within three metres of the hub for the setup. Afterwards you can take it back to its place. If the lamp was connected to another system, reset it first.

**Lamps react slowly.** Zigbee and Wi-Fi use the same frequencies. Change the Zigbee channel in the app under "Hub > Radio". Channel 25 is usually the least disturbed. The change takes a few minutes, and all lamps move to the new channel by themselves.

**The hub disappears from the app from time to time.** Some routers disconnect devices that send little data. Give the hub a fixed address in the settings of the router.

**The voice assistant does not know a new lamp.** Ask the assistant to search for devices again. Lamps appear with the name that they have in the Talvik app.

## Technical data

- Radio: Zigbee 3.0, Bluetooth 5.2, Wi-Fi at 2.4 and 5 gigahertz
- Network connection: 100 megabits per second
- Power consumption: 2.4 watts on average
- Size: 98 by 98 by 28 millimetres; weight: 140 grams
- Protection class III, IP20

The hub is covered by the Home warranty. It is not suitable for commercial installations with more than 64 lamps; use the DALI gateway TG-500 for those.
