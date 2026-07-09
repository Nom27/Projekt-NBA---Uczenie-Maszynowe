### Metryka na podstawie metody ocenianie prowadzącego ###

def Metryka_pkt(nba_team, rookie_team):

    pkt=0
    pkt_r=0
    max_pkt=450 # OSOBNO DLA NBA i ROOKIE # 10*(15+10) + 40*(3+2)
    max_pkt_nba = 270 # 10*15+40*3
    max_pkt_rookie = 180 # 10*10+40*2

    ########### NBA TEAM ############
    if len(nba_team)==15:
        for i in range(5):
            if nba_team[i]==1: pkt+=10
            elif nba_team[i]==2: pkt+=8
            elif nba_team[i]==3: pkt+=6

        for i in range(5,10):
            if nba_team[i]==2: pkt+=10
            elif nba_team[i]==1 or nba_team[i]==3: pkt+=8

        for i in range(10,15):
            if nba_team[i]==3: pkt+=10
            elif nba_team[i]==2: pkt+=8
            elif nba_team[i]==1: pkt+=6


    ########### ROOKIE TEAM ############
    if len(rookie_team) == 10:
        for i in range(5):
            if rookie_team[i]==1: pkt_r+=10
            elif rookie_team[i]==2: pkt_r+=8

        for i in range(5,10):
            if rookie_team[i]==2: pkt_r+=10
            elif rookie_team[i]==1: pkt_r+=8


    ####### BONUS ########

    ########### NBA TEAM ############
    if len(nba_team) == 15:
        for j in range(3):
            b1 = 0
            for i in range(5):
                indeks = (j * 5) + i
                if nba_team[indeks] == (j + 1):
                    b1 += 1
            if b1 == 2: pkt += 5
            elif b1 == 3: pkt += 10
            elif b1 == 4: pkt += 20
            elif b1 == 5: pkt += 40

    ########### ROOKIE TEAM ############
    if len(rookie_team) == 10:
        for j in range(2):
            b1 = 0
            for i in range(5):
                indeks = (j * 5) + i
                if rookie_team[indeks] == (j + 1):
                    b1 += 1
            if b1 == 2: pkt_r += 5
            elif b1 == 3: pkt_r += 10
            elif b1 == 4: pkt_r += 20
            elif b1 == 5: pkt_r += 40

    if len(nba_team) < 15:
        print('Za mało graczy w nba_team')
    if len(rookie_team) < 10:
        print('Za mało graczy w rookie_team')

    PROCENT_nba=pkt/max_pkt_nba
    PROCENT_rookie=pkt_r/max_pkt_rookie
    return [PROCENT_nba, PROCENT_rookie]

## Metryka na podstawie ile % zawodników było trafionych do odpowiedniej grupy

def Metryka_ile_trafionych(nba_team, rookie_team):

    pkt=0
    pkt_r=0
    max_pkt = 35
    max_pkt_nba = 15
    max_pkt_rookie = 10

    ########### NBA TEAM ############
    if len(nba_team) == 15:
        for i in range(5):
            if nba_team[i]==1: pkt+=1

        for i in range(5,10):
            if nba_team[i]==2: pkt+=1

        for i in range(10,15):
            if nba_team[i]==3: pkt+=1


    ########### ROOKIE TEAM ############
    if len(rookie_team) == 10:
        for i in range(5):
            if rookie_team[i]==1: pkt_r+=1

        for i in range(5,10):
            if rookie_team[i]==2: pkt_r+=1

    if len(nba_team) < 15:
        print('Za mało graczy w nba_team')
    if len(rookie_team) < 10:
        print('Za mało graczy w rookie_team')

    PROCENT_nba=pkt/max_pkt_nba
    PROCENT_rookie=pkt_r/max_pkt_rookie
    return [PROCENT_nba, PROCENT_rookie]